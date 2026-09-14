"""Exact vLLM routing for ECG visual-prompt inference.

Qwen3.5 mixes full-attention layers with recurrent linear-attention layers.
This module mirrors :class:`vpt.routing.VisualPromptController` inside vLLM:

* visual-prompt keys are visible only to visual-prompt and image queries in
  full-attention layers;
* visual-prompt inputs are zeroed at each recurrent token mixer while the
  residual and token-wise MLP paths remain active.

The FlexAttention patch is process-local and is installed only when the custom
model is selected by the dedicated evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.attention.backends import flex_attention as flex_backend


LOGGER = init_logger(__name__)
CUSTOM_ARCHITECTURE = "ECGQwen3_5VisualPromptForConditionalGeneration"


@dataclass(frozen=True)
class VisualPromptRoutingConfig:
    direct_tokens: int
    visual_tokens: int
    prompt_embed_token_id: int
    max_image_ranges: int

    @property
    def total_tokens(self) -> int:
        return self.direct_tokens + self.visual_tokens


_ROUTING_CONFIG: VisualPromptRoutingConfig | None = None
_FLEX_PATCH_INSTALLED = False
_ORIGINAL_GET_PAGED_MASK_MOD = None
_ORIGINAL_GET_MASK_MOD = None
_MODEL_REGISTERED = False


def visual_prompt_placeholder_mask(
    input_ids: torch.Tensor,
    *,
    prompt_embed_token_id: int,
    direct_tokens: int,
    visual_tokens: int,
) -> torch.Tensor:
    """Return visual-prompt positions in vLLM's packed input-token vector."""
    if input_ids.ndim != 1:
        raise ValueError(
            "vLLM visual-prompt routing expects packed 1D input_ids; "
            f"got {tuple(input_ids.shape)}"
        )
    if direct_tokens < 0 or visual_tokens <= 0:
        raise ValueError("direct_tokens must be >= 0 and visual_tokens must be > 0")

    placeholder = input_ids == prompt_embed_token_id
    if not bool(placeholder.any()):
        return placeholder

    previous = torch.zeros_like(placeholder)
    previous[1:] = placeholder[:-1]
    starts = placeholder & ~previous
    indices = torch.arange(input_ids.numel(), device=input_ids.device)
    start_candidates = torch.where(starts, indices, torch.zeros_like(indices))
    run_start = torch.cummax(start_candidates, dim=0).values
    offsets = indices - run_start
    total_tokens = direct_tokens + visual_tokens

    run_ids = torch.cumsum(starts.to(torch.int64), dim=0) - 1
    run_count = int(starts.sum().item())
    for run_index in range(run_count):
        count = int((placeholder & (run_ids == run_index)).sum().item())
        if count != total_tokens:
            raise RuntimeError(
                "Prompt-embedding run has "
                f"{count} tokens; expected exactly {total_tokens}. "
                "Keep vLLM chunked prefill disabled for exact routing."
            )

    return placeholder & (offsets >= direct_tokens) & (offsets < total_tokens)


def visual_prompt_logical_mask(
    logical_q_idx: torch.Tensor,
    logical_kv_idx: torch.Tensor,
    *,
    visual_prompt_range: tuple[int, int],
    image_ranges: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Pure logical visibility rule used by deterministic unit tests."""
    visual_start, visual_end = visual_prompt_range
    visual_key = (logical_kv_idx >= visual_start) & (logical_kv_idx <= visual_end)
    allowed_query = (logical_q_idx >= visual_start) & (logical_q_idx <= visual_end)
    for image_start, image_end in image_ranges:
        allowed_query = allowed_query | (
            (logical_q_idx >= image_start) & (logical_q_idx <= image_end)
        )
    return (logical_q_idx >= logical_kv_idx) & ~(visual_key & ~allowed_query)


def _split_prompt_and_image_ranges(
    mm_prefix_range: dict[int, list[tuple[int, int]]],
    total_prefix_tokens: int,
) -> dict[int, tuple[tuple[int, int], tuple[tuple[int, int], ...]]]:
    """Identify learned-prompt and image ranges for each scheduled request.

    Unlike the SceneMap source implementation, an empty image-range tuple is
    valid. It represents this project's explicit ``no_image`` ablation; the
    visual prompts can then attend only to themselves.
    """
    split = {}
    for request_index, raw_ranges in mm_prefix_range.items():
        ranges = sorted((int(start), int(end)) for start, end in raw_ranges)
        candidates = [
            item for item in ranges if item[1] - item[0] + 1 == total_prefix_tokens
        ]
        if not candidates:
            # Frozen comparison requests may still contain image ranges. They
            # have no learned prompt and therefore use the native causal mask.
            # A partial VPT placeholder run is rejected independently by
            # ``visual_prompt_placeholder_mask`` before the decoder layers.
            continue
        prefix_range = candidates[0]
        if prefix_range != ranges[0]:
            raise RuntimeError(
                "The visual prompt embedding must precede every image range; "
                f"got {ranges}."
            )
        image_ranges = tuple(item for item in ranges if item != prefix_range)
        split[request_index] = (prefix_range, image_ranges)
    return split


def _install_large_kv_address_fix() -> None:
    """Fix multiplication overflow for large KV addresses in PyTorch FlexAttention prefill."""
    from importlib import import_module
    import os
    from pathlib import Path
    from torch._inductor.runtime.runtime_utils import cache_dir

    kernel = import_module("torch._inductor.kernel.flex.flex_attention")
    template = kernel.flex_attention_template
    if getattr(template, "_ecg_large_kv_address_fixed", False):
        return
    source = "".join(
        kernel.load_flex_template(name)
        for name in ("flex_attention", "utilities", "common")
    )
    original = "ptr = ptr + offs_m[:, None] * stride_m + offs_n[None, :] * stride_n"
    # KV page indices are int32; promote before multiplying by the stride, as a later cast cannot undo overflow.
    # Replace only this process's prefill template, leaving dependency files, attention rules and scheduling unchanged.
    replacement = (
        "ptr = ptr + offs_m[:, None].to(tl.int64) * stride_m "
        "+ offs_n[None, :].to(tl.int64) * stride_n"
    )
    if source.count(original) != 1:
        raise RuntimeError(
            "FlexAttention template changed; revalidate the large-KV address fix"
        )
    # The old FX cache key omits template content; use a separate namespace to exclude kernels built before the fix.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(
        Path(cache_dir()) / "ecg_vpt_int64_kv_v1"
    )
    template.template = template._template_from_string(
        source.replace(original, replacement)
    )
    template._ecg_large_kv_address_fixed = True
    LOGGER.info("Enabled 64-bit pointer arithmetic for FlexAttention prefill KV loads")


def _install_flex_attention_patch(config: VisualPromptRoutingConfig) -> None:
    """Install the process-local exact mask on vLLM FlexAttention metadata."""
    global _ROUTING_CONFIG
    global _FLEX_PATCH_INSTALLED
    global _ORIGINAL_GET_PAGED_MASK_MOD
    global _ORIGINAL_GET_MASK_MOD

    if _ROUTING_CONFIG is not None and _ROUTING_CONFIG != config:
        raise RuntimeError(
            "A different visual-prompt routing configuration is already active: "
            f"{_ROUTING_CONFIG} versus {config}."
        )
    _ROUTING_CONFIG = config
    _install_large_kv_address_fix()
    if _FLEX_PATCH_INSTALLED:
        return

    metadata_cls = flex_backend.FlexAttentionMetadata
    _ORIGINAL_GET_PAGED_MASK_MOD = metadata_cls.get_paged_mask_mod
    _ORIGINAL_GET_MASK_MOD = metadata_cls.get_mask_mod

    def get_visual_prompt_paged_mask_mod(self):
        routing = _ROUTING_CONFIG
        if routing is None or not self.mm_prefix_range:
            return _ORIGINAL_GET_PAGED_MASK_MOD(self)
        if self.doc_ids is None:
            raise RuntimeError("FlexAttention doc_ids are required for paged routing")

        request_ranges = _split_prompt_and_image_ranges(
            self.mm_prefix_range,
            routing.total_tokens,
        )
        request_lookup = self.doc_ids
        max_requests = int(self.block_table.shape[0])
        max_image_ranges = routing.max_image_ranges
        host_routes = [[-1] * (2 + 2 * max_image_ranges) for _ in range(max_requests)]
        for request_index, (prefix_range, image_ranges) in request_ranges.items():
            if request_index >= max_requests:
                raise RuntimeError(
                    f"Request index {request_index} exceeds routing table size "
                    f"{max_requests}."
                )
            if len(image_ranges) > max_image_ranges:
                raise RuntimeError(
                    f"Request {request_index} has {len(image_ranges)} image ranges; "
                    f"configured maximum is {max_image_ranges}."
                )
            prefix_start, _prefix_end = prefix_range
            row = host_routes[request_index]
            row[0] = prefix_start + routing.direct_tokens
            row[1] = prefix_start + routing.total_tokens - 1
            for image_index, (image_start, image_end) in enumerate(image_ranges):
                row[2 + image_index] = image_start
                row[2 + max_image_ranges + image_index] = image_end
        route_table = torch.tensor(
            host_routes,
            dtype=torch.int32,
            device=self.block_table.device,
        )

        def final_mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            physical_kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            del b, h
            is_valid, logical_q_idx, logical_kv_idx = self._convert_physical_to_logical(
                request_lookup,
                q_idx,
                physical_kv_idx,
            )
            q_request = request_lookup[q_idx]
            route = route_table[q_request.to(torch.long)]
            visual_start = route[0]
            visual_end = route[1]
            image_starts = route[2 : 2 + max_image_ranges]
            image_ends = route[2 + max_image_ranges : 2 + 2 * max_image_ranges]

            causal = logical_q_idx >= logical_kv_idx
            has_route = visual_start >= 0
            visual_key = (logical_kv_idx >= visual_start) & (
                logical_kv_idx <= visual_end
            )
            visual_query = (logical_q_idx >= visual_start) & (
                logical_q_idx <= visual_end
            )
            image_query = (
                (image_starts >= 0)
                & (logical_q_idx >= image_starts)
                & (logical_q_idx <= image_ends)
            ).any(dim=-1)
            routed = causal & ~(visual_key & ~(visual_query | image_query))
            return is_valid & torch.where(has_route, routed, causal)

        return final_mask_mod

    def get_visual_prompt_mask_mod(self):
        routing = _ROUTING_CONFIG
        if routing is None or not self.uses_paged_kv:
            return _ORIGINAL_GET_MASK_MOD(self)
        mask_mod = self.get_paged_mask_mod()
        if self.sliding_window is not None:
            mask_mod = flex_backend.and_masks(
                mask_mod,
                self.get_sliding_window_mask_mod(),
            )
        return mask_mod

    metadata_cls.get_paged_mask_mod = get_visual_prompt_paged_mask_mod
    metadata_cls.get_mask_mod = get_visual_prompt_mask_mod
    _FLEX_PATCH_INSTALLED = True
    LOGGER.info(
        "Installed exact ECG VPT FlexAttention routing: direct=%d, visual=%d",
        config.direct_tokens,
        config.visual_tokens,
    )


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class ECGQwen3_5VisualPromptForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Qwen3.5 vLLM model with exact visual-prompt routing."""

    requires_raw_input_tokens: ClassVar[bool] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        hf_config = vllm_config.model_config.hf_config
        routing = VisualPromptRoutingConfig(
            direct_tokens=int(getattr(hf_config, "ecg_vpt_n_direct_tokens")),
            visual_tokens=int(getattr(hf_config, "ecg_vpt_n_visual_tokens")),
            prompt_embed_token_id=int(
                getattr(hf_config, "ecg_vpt_prompt_embed_token_id")
            ),
            max_image_ranges=int(getattr(hf_config, "ecg_vpt_max_image_ranges", 1)),
        )
        if routing.total_tokens <= 0:
            raise ValueError("visual prompt must contain at least one token")
        if routing.max_image_ranges <= 0:
            raise ValueError("max_image_ranges must be positive")
        _install_flex_attention_patch(routing)
        self._ecg_vpt_routing = routing
        self._ecg_vpt_hook_handles = []
        self._ecg_vpt_logged_linear_route = False

        linear_layers = 0
        full_layers = 0
        for layer in self.language_model.model.layers:
            if getattr(layer, "layer_type", None) == "linear_attention":
                self._ecg_vpt_hook_handles.append(
                    layer.linear_attn.register_forward_pre_hook(
                        self._linear_attention_pre_hook,
                        with_kwargs=True,
                    )
                )
                linear_layers += 1
            elif getattr(layer, "layer_type", None) == "full_attention":
                full_layers += 1
        if not linear_layers or not full_layers:
            raise RuntimeError(
                "expected Qwen3.5 to contain both linear- and full-attention layers"
            )
        LOGGER.info(
            "ECG VPT custom model active: %d linear layers, %d full layers",
            linear_layers,
            full_layers,
        )

    def _linear_attention_pre_hook(self, module, args, kwargs):
        del module
        hidden_states = kwargs.get("hidden_states")
        positional = False
        if hidden_states is None:
            if not args:
                raise RuntimeError("linear-attention hook received no hidden states")
            hidden_states = args[0]
            positional = True

        visual_mask = getattr(self, "_ecg_vpt_visual_prompt_mask", None)
        if visual_mask is None:
            raise RuntimeError(
                "visual-prompt mask was not prepared before decoder layers"
            )
        if visual_mask.shape[0] != hidden_states.shape[0]:
            raise RuntimeError(
                "packed visual-prompt mask length does not match hidden states: "
                f"{visual_mask.shape[0]} versus {hidden_states.shape[0]}"
            )
        if bool(visual_mask.any()):
            hidden_states = hidden_states.masked_fill(visual_mask[:, None], 0)
            if not self._ecg_vpt_logged_linear_route:
                LOGGER.info(
                    "Verified recurrent-token-mixer bypass for %d visual-prompt "
                    "positions in this scheduler step",
                    int(visual_mask.sum().item()),
                )
                self._ecg_vpt_logged_linear_route = True
        if positional:
            args = (hidden_states, *args[1:])
        else:
            kwargs["hidden_states"] = hidden_states
        return args, kwargs

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        if input_ids is None:
            raise RuntimeError("exact ECG VPT inference requires raw input tokens")
        self._ecg_vpt_visual_prompt_mask = visual_prompt_placeholder_mask(
            input_ids,
            prompt_embed_token_id=self._ecg_vpt_routing.prompt_embed_token_id,
            direct_tokens=self._ecg_vpt_routing.direct_tokens,
            visual_tokens=self._ecg_vpt_routing.visual_tokens,
        )
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


def register_visual_prompt_model() -> None:
    """Register the custom architecture in the current vLLM process."""
    global _MODEL_REGISTERED
    if _MODEL_REGISTERED:
        return

    from vllm import ModelRegistry

    ModelRegistry.register_model(
        CUSTOM_ARCHITECTURE,
        "vpt.vllm_routing:ECGQwen3_5VisualPromptForConditionalGeneration",
    )
    _MODEL_REGISTERED = True


class ECGVisualPromptWorkerExtension:
    """Register the custom model in spawned tensor-parallel workers."""

    _ecg_vpt_model_registered = register_visual_prompt_model()
