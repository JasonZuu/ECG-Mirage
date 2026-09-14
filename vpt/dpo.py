"""Reference-based conditional DPO for correct versus mismatched ECG images."""

from __future__ import annotations

from typing import Any

import torch

from common import conditional_dpo_losses

from .adapter import ScenePromptAdapter, visual_orthogonality_loss
from .method import VisualPromptModel


class VisualPromptDPOModel(VisualPromptModel):
    """VPT policy trained to prefer gold answers under the matching ECG."""

    def __init__(
        self,
        backbone,
        adapter: ScenePromptAdapter,
        reference_adapter: ScenePromptAdapter,
        marker_id: int,
        prompt_config: dict[str, Any],
        dpo_config: dict[str, Any],
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__(
            backbone,
            adapter,
            marker_id,
            prompt_config,
            activation_checkpointing=activation_checkpointing,
        )
        if (
            reference_adapter.scene_names != adapter.scene_names
            or reference_adapter.hidden_size != adapter.hidden_size
            or reference_adapter.num_tokens != adapter.num_tokens
        ):
            self.close()
            raise ValueError(
                "reference and policy VPT adapters must have identical layout"
            )
        self.beta = float(dpo_config["beta"])
        self.label_smoothing = float(dpo_config["label_smoothing"])
        self.sft_weight = float(dpo_config["sft_weight"])
        self._reference_scene_to_index = dict(reference_adapter.scene_to_index)
        self.register_buffer(
            "reference_scene_embeddings",
            reference_adapter.scene_embeddings.detach().clone(),
            persistent=True,
        )

    def reference_embeddings(self, scene_names: list[str]) -> torch.Tensor:
        unknown = sorted(set(scene_names) - self._reference_scene_to_index.keys())
        if unknown:
            raise KeyError(f"reference adapter lacks tasks: {unknown}")
        indices = torch.tensor(
            [self._reference_scene_to_index[name] for name in scene_names],
            device=self.reference_scene_embeddings.device,
        )
        return self.reference_scene_embeddings.index_select(0, indices)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        chosen = batch["chosen"]
        rejected = batch["rejected"]
        if (
            chosen["sample_ids"] != rejected["sample_ids"]
            or chosen["task_names"] != rejected["task_names"]
        ):
            raise ValueError(
                "chosen/rejected batches must contain identical ordered pairs"
            )

        policy_embeddings = self.adapter.get_embeddings(chosen["task_names"])
        policy_chosen, chosen_counts = self.sequence_logps(
            chosen,
            embeddings=policy_embeddings,
        )
        policy_rejected, rejected_counts = self.sequence_logps(
            rejected,
            embeddings=policy_embeddings,
        )
        if not torch.equal(chosen_counts, rejected_counts):
            raise RuntimeError("chosen/rejected answer token counts differ")

        reference_embeddings = self.reference_embeddings(chosen["task_names"])
        with torch.no_grad():
            reference_chosen, _ = self.sequence_logps(
                chosen,
                embeddings=reference_embeddings,
            )
            reference_rejected, _ = self.sequence_logps(
                rejected,
                embeddings=reference_embeddings,
            )

        pair_losses, reward_margin = conditional_dpo_losses(
            policy_chosen,
            policy_rejected,
            reference_chosen,
            reference_rejected,
            beta=self.beta,
            label_smoothing=self.label_smoothing,
        )
        dpo_loss = pair_losses.mean()
        sft_loss = -(policy_chosen / chosen_counts).mean()
        orthogonality = visual_orthogonality_loss(
            policy_embeddings,
            self.num_direct_tokens,
        )
        loss = (
            dpo_loss
            + self.sft_weight * sft_loss
            + self.orthogonality_weight * orthogonality
        )
        return {
            "loss": loss,
            "dpo_loss": dpo_loss.detach(),
            "sft_loss": sft_loss.detach(),
            "orthogonality_loss": orthogonality.detach(),
            "policy_margin": (policy_chosen - policy_rejected).mean().detach(),
            "reference_margin": (reference_chosen - reference_rejected).mean().detach(),
            "reward_margin": reward_margin.mean().detach(),
            "preference_accuracy": reward_margin.gt(0).float().mean().detach(),
        }
