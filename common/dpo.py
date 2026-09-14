"""Shared reference-relative DPO objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def conditional_dpo_losses(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    *,
    beta: float,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-pair DPO losses and reference-relative reward margins."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")
    shapes = {
        tuple(value.shape)
        for value in (
            policy_chosen_logps,
            policy_rejected_logps,
            reference_chosen_logps,
            reference_rejected_logps,
        )
    }
    if len(shapes) != 1:
        raise ValueError("all DPO log-probability tensors must share one shape")
    policy_margin = policy_chosen_logps - policy_rejected_logps
    reference_margin = reference_chosen_logps - reference_rejected_logps
    reward_margin = beta * (policy_margin - reference_margin)
    losses = -(
        (1.0 - label_smoothing) * F.logsigmoid(reward_margin)
        + label_smoothing * F.logsigmoid(-reward_margin)
    )
    return losses, reward_margin
