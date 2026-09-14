"""Modality-restricted attention routing for learned visual prompt tokens.

The first ``num_direct_tokens`` markers are ordinary soft prompts.  The
remaining markers are visual prompts: only visual-prompt and image/video
queries may attend to their keys.  Qwen3.5 recurrent layers additionally
bypass token mixing for visual-prompt positions because their recurrent kernel
cannot represent a pairwise attention mask.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _language_layers(backbone: nn.Module) -> Any:
    core = getattr(backbone, "model", backbone)
    language_model = getattr(core, "language_model", None)
    if language_model is None and hasattr(core, "layers"):
        language_model = core
    layers = getattr(language_model, "layers", None)
    if layers is None:
        for module in backbone.modules():
            if type(module).__name__ == "Qwen3_5TextModel":
                layers = getattr(module, "layers", None)
                break
    if layers is None:
        raise TypeError("could not find a supported language-model layer stack")
    return layers


class VisualPromptController:
    """管理 Qwen3.5 的完整注意力掩码与循环混合层 hook。"""

    def __init__(
        self,
        backbone: nn.Module,
        num_direct_tokens: int,
        num_visual_tokens: int,
    ) -> None:
        if num_direct_tokens < 0 or num_visual_tokens <= 0:
            raise ValueError("direct tokens must be >= 0 and visual tokens must be > 0")
        self.num_direct_tokens = num_direct_tokens
        self.num_visual_tokens = num_visual_tokens
        self.num_tokens = num_direct_tokens + num_visual_tokens
        self._visual_keys: torch.Tensor | None = None
        self._visual_queries: torch.Tensor | None = None
        self._mask_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._handles: list[Any] = []
        self.full_attention_layers = 0
        self.local_attention_layers = 0

        # Qwen3.5 同时包含完整注意力层与循环混合层，两条路径都需要限制提示访问。
        for layer in _language_layers(backbone):
            layer_type = getattr(
                layer, "layer_type", getattr(layer, "block_type", None)
            )
            if layer_type == "full_attention":
                self._handles.append(
                    layer.self_attn.register_forward_pre_hook(
                        self._attention_pre_hook, with_kwargs=True
                    )
                )
                self.full_attention_layers += 1
            elif layer_type == "linear_attention":
                self._handles.append(
                    layer.linear_attn.register_forward_pre_hook(
                        self._linear_pre_hook, with_kwargs=True
                    )
                )
                self.local_attention_layers += 1
        if not self.full_attention_layers or not self.local_attention_layers:
            self.close()
            raise TypeError(
                "visual routing requires Qwen3.5 full+linear attention layers"
            )

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def set_batch(
        self,
        input_ids: torch.Tensor,
        marker_token_id: int,
        attention_mask: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None,
    ) -> None:
        valid = (
            attention_mask.bool()
            if attention_mask is not None
            else torch.ones_like(input_ids, dtype=torch.bool)
        )
        visual_keys = torch.zeros_like(valid)
        for row in range(input_ids.shape[0]):
            positions = torch.nonzero(
                (input_ids[row] == marker_token_id) & valid[row], as_tuple=False
            ).flatten()
            if positions.numel() < self.num_tokens:
                raise ValueError(
                    f"row {row} has {positions.numel()} marker tokens; expected {self.num_tokens}"
                )
            visual_positions = positions[
                self.num_direct_tokens : self.num_direct_tokens + self.num_visual_tokens
            ]
            visual_keys[row, visual_positions] = True
        if mm_token_type_ids is None:
            raise ValueError(
                "the processor did not return mm_token_type_ids; exact visual routing "
                "requires a supported Qwen3.5 processor"
            )
        image_queries = (mm_token_type_ids > 0) & valid
        self._visual_keys = visual_keys
        self._visual_queries = image_queries | visual_keys
        self._mask_cache.clear()

    def _batch_masks(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._visual_keys is None or self._visual_queries is None:
            raise RuntimeError("set_batch() must be called before model.forward()")
        return self._visual_keys.to(device), self._visual_queries.to(device)

    def _linear_pre_hook(self, module, args, kwargs):
        hidden = kwargs.get("hidden_states")
        positional = hidden is None
        if positional:
            if not args:
                raise RuntimeError("linear attention hook received no hidden states")
            hidden = args[0]
        visual_keys, _ = self._batch_masks(hidden.device)
        if hidden.shape[1] == visual_keys.shape[1]:
            hidden = hidden.masked_fill(visual_keys.unsqueeze(-1), 0)
            if positional:
                args = (hidden, *args[1:])
            else:
                kwargs["hidden_states"] = hidden
        return args, kwargs

    def _attention_pre_hook(self, module, args, kwargs):
        hidden = kwargs.get("hidden_states")
        if hidden is None:
            if not args:
                raise RuntimeError("attention hook received no hidden states")
            hidden = args[0]
        visual_keys, visual_queries = self._batch_masks(hidden.device)
        native_mask = kwargs.get("attention_mask")
        if native_mask is not None and native_mask.ndim != 4:
            raise ValueError(
                f"expected a 4D attention mask, got {tuple(native_mask.shape)}"
            )
        query_length = hidden.shape[1]
        key_length = native_mask.shape[-1] if native_mask is not None else query_length
        cache_key = (
            getattr(module, "layer_type", None),
            hidden.device,
            hidden.dtype,
            query_length,
            key_length,
        )
        custom_mask = self._mask_cache.get(cache_key)
        if custom_mask is None:
            batch_size = hidden.shape[0]
            keys = visual_keys[:, :key_length]
            if keys.shape[1] < key_length:
                keys = torch.nn.functional.pad(keys, (0, key_length - keys.shape[1]))
            allowed_queries = (
                visual_queries
                if query_length == visual_queries.shape[1]
                else torch.zeros(
                    batch_size, query_length, dtype=torch.bool, device=hidden.device
                )
            )
            blocked = keys[:, None, None, :] & ~allowed_queries[:, None, :, None]
            if native_mask is None:
                query_offset = key_length - query_length
                queries = (
                    torch.arange(query_length, device=hidden.device) + query_offset
                )
                keys_position = torch.arange(key_length, device=hidden.device)
                causal_blocked = keys_position.view(1, 1, 1, -1) > queries.view(
                    1, 1, -1, 1
                )
                custom_mask = torch.zeros(
                    batch_size,
                    1,
                    query_length,
                    key_length,
                    dtype=hidden.dtype,
                    device=hidden.device,
                )
                custom_mask.masked_fill_(
                    causal_blocked | blocked, torch.finfo(hidden.dtype).min
                )
            elif native_mask.dtype == torch.bool:
                custom_mask = native_mask
                if custom_mask.shape[0] == 1 and batch_size > 1:
                    custom_mask = custom_mask.expand(batch_size, -1, -1, -1)
                custom_mask = custom_mask.clone() & ~blocked
            else:
                custom_mask = native_mask
                if custom_mask.shape[0] == 1 and batch_size > 1:
                    custom_mask = custom_mask.expand(batch_size, -1, -1, -1)
                custom_mask = custom_mask.clone()
                custom_mask.masked_fill_(blocked, torch.finfo(custom_mask.dtype).min)
            custom_mask = custom_mask.contiguous()
            self._mask_cache = {cache_key: custom_mask}
        kwargs["attention_mask"] = custom_mask
        return args, kwargs
