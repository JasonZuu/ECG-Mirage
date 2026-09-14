"""VPT-specific model wrapper, embedding hook, generation hook, and persistence."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn

from common import (
    atomic_json,
    target_suffix_causal_lm_loss,
    target_suffix_logits_to_keep,
    target_suffix_sequence_logps,
)
from .adapter import (
    ScenePromptAdapter,
    replace_prefix_embeddings_in_output,
    visual_orthogonality_loss,
)
from .routing import VisualPromptController


@contextmanager
def installed_visual_prompt_hook(
    backbone: nn.Module,
    adapter: ScenePromptAdapter,
    controller: VisualPromptController,
    scene_names: Sequence[str],
    marker_id: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None,
    embeddings: torch.Tensor | None = None,
) -> Iterator[None]:
    """Apply visual prompts inside the root forward/prefill and preserve FSDP order."""
    controller.set_batch(input_ids, marker_id, attention_mask, mm_token_type_ids)
    prompt_values = (
        adapter.get_embeddings(list(scene_names)) if embeddings is None else embeddings
    )
    embedding_layer = backbone.get_input_embeddings()
    replacements = 0

    def replace_output(_module, args, output):
        nonlocal replacements
        if not args or not torch.is_tensor(args[0]) or not torch.is_tensor(output):
            return output
        embedded_ids = args[0]
        if (
            embedded_ids.shape != input_ids.shape
            or embedded_ids.device != input_ids.device
        ):
            return output
        replacements += 1
        if replacements > 1:
            raise RuntimeError("visual prompt was applied more than once")
        return replace_prefix_embeddings_in_output(
            output, input_ids, prompt_values, marker_id, attention_mask
        )

    handle = embedding_layer.register_forward_hook(replace_output)
    completed = False
    try:
        yield
        completed = True
    finally:
        handle.remove()
        if completed and replacements != 1:
            raise RuntimeError(
                f"expected one visual-prompt replacement, observed {replacements}"
            )


class VisualPromptModel(nn.Module):
    """Frozen VLM plus scene-indexed prompts with visual-only attention routing."""

    def __init__(
        self,
        backbone: nn.Module,
        adapter: ScenePromptAdapter,
        marker_id: int,
        prompt_config: dict[str, Any],
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.adapter = adapter
        self.marker_id = int(marker_id)
        self.num_direct_tokens = int(prompt_config["num_direct_tokens"])
        self.dropout = float(prompt_config["dropout"])
        self.orthogonality_weight = float(prompt_config["orthogonality_weight"])
        self.activation_checkpointing = bool(activation_checkpointing)
        self.controller = VisualPromptController(
            backbone,
            self.num_direct_tokens,
            int(prompt_config["num_visual_tokens"]),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.activation_checkpointing:
            self.backbone.train()
        else:
            self.backbone.eval()
        self.adapter.train(mode)
        return self

    def close(self) -> None:
        self.controller.close()

    def sequence_logps(
        self,
        batch: dict[str, Any],
        embeddings: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return summed assistant-token log probabilities for every sample."""
        labels = batch["labels"]
        excluded = {"labels", "sample_ids", "task_names"}
        inputs = {key: value for key, value in batch.items() if key not in excluded}
        with installed_visual_prompt_hook(
            self.backbone,
            self.adapter,
            self.controller,
            batch["task_names"],
            self.marker_id,
            batch["input_ids"],
            batch.get("attention_mask"),
            batch.get("mm_token_type_ids"),
            embeddings=embeddings,
        ):
            outputs = self.backbone(
                **inputs,
                logits_to_keep=target_suffix_logits_to_keep(labels),
            )
        return target_suffix_sequence_logps(outputs.logits, labels)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        embeddings = self.adapter.get_embeddings(batch["task_names"])
        orthogonality = visual_orthogonality_loss(embeddings, self.num_direct_tokens)
        if self.training and self.dropout:
            direct = embeddings[:, : self.num_direct_tokens]
            visual = embeddings[:, self.num_direct_tokens :]
            keep_probability = 1.0 - self.dropout
            keep = (
                torch.rand(
                    (*visual.shape[:2], 1),
                    device=visual.device,
                    dtype=torch.float32,
                )
                < keep_probability
            ).to(visual.dtype)
            embeddings = torch.cat([direct, visual * keep / keep_probability], dim=1)
        labels = batch["labels"]
        excluded = {"labels", "sample_ids", "task_names"}
        inputs = {key: value for key, value in batch.items() if key not in excluded}
        with installed_visual_prompt_hook(
            self.backbone,
            self.adapter,
            self.controller,
            batch["task_names"],
            self.marker_id,
            batch["input_ids"],
            batch.get("attention_mask"),
            batch.get("mm_token_type_ids"),
            embeddings=embeddings,
        ):
            outputs = self.backbone(
                **inputs, logits_to_keep=target_suffix_logits_to_keep(labels)
            )
        task_loss = target_suffix_causal_lm_loss(outputs.logits, labels)
        loss = task_loss + self.orthogonality_weight * orthogonality
        return {
            "loss": loss,
            "task_loss": task_loss.detach(),
            "orthogonality_loss": orthogonality.detach(),
        }


def save_adapter(
    adapter: ScenePromptAdapter,
    output_dir: str | Path,
    *,
    config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    adapter.metadata.update(metadata)
    adapter.save(output / "adapter_model.pt")
    atomic_json(
        output / "adapter_config.json",
        {
            "method": str(config.get("method", "visual_prompt_tuning")),
            "base_model_name_or_path": str(config["model"]["name_or_path"]),
            **config["visual_prompt_tuning"],
        },
    )
    atomic_json(output / "training_metadata.json", metadata)


def load_adapter(path: str | Path) -> ScenePromptAdapter:
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        source = source / "adapter_model.pt"
    return ScenePromptAdapter.load(source)
