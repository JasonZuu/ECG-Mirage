"""Learnable scene prompt table and embedding replacement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ScenePromptAdapter(nn.Module):
    """One learnable ``(num_tokens, hidden_size)`` prompt per scene."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        scene_names: list[str],
        hidden_size: int,
        num_tokens: int,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if not scene_names or len(set(scene_names)) != len(scene_names):
            raise ValueError("scene_names must be a non-empty list of unique names")
        if hidden_size <= 0 or num_tokens <= 0:
            raise ValueError("hidden_size and num_tokens must be positive")
        self.scene_names = list(scene_names)
        self.hidden_size = int(hidden_size)
        self.num_tokens = int(num_tokens)
        self.scene_to_index = {name: index for index, name in enumerate(scene_names)}
        self.metadata: dict[str, Any] = {}
        self.scene_embeddings = nn.Parameter(
            torch.empty(len(scene_names), num_tokens, hidden_size)
        )
        nn.init.normal_(self.scene_embeddings, std=init_std)

    def get_embeddings(self, scene_names: list[str]) -> torch.Tensor:
        unknown = sorted(set(scene_names) - self.scene_to_index.keys())
        if unknown:
            raise KeyError(f"scenes are absent from the adapter: {unknown}")
        indices = torch.tensor(
            [self.scene_to_index[name] for name in scene_names],
            device=self.scene_embeddings.device,
        )
        return self.scene_embeddings.index_select(0, indices)

    def checkpoint(self) -> dict[str, Any]:
        return {
            "format_version": self.FORMAT_VERSION,
            "hidden_size": self.hidden_size,
            "num_tokens": self.num_tokens,
            "metadata": dict(self.metadata),
            "scene_embeddings": {
                name: self.scene_embeddings[index].detach().cpu().clone()
                for index, name in enumerate(self.scene_names)
            },
        }

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        torch.save(self.checkpoint(), temporary)
        temporary.replace(output)

    @classmethod
    def load(cls, path: str | Path) -> "ScenePromptAdapter":
        state = torch.load(path, map_location="cpu", weights_only=False)
        scene_names = sorted(state["scene_embeddings"])
        adapter = cls(scene_names, int(state["hidden_size"]), int(state["num_tokens"]))
        with torch.no_grad():
            for index, name in enumerate(scene_names):
                adapter.scene_embeddings[index].copy_(state["scene_embeddings"][name])
        adapter.metadata = dict(state.get("metadata", {}))
        return adapter


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


@torch.no_grad()
def initialize_adapter(
    model: nn.Module,
    adapter: ScenePromptAdapter,
    marker_token_id: int,
    method: str,
    seed: int,
) -> None:
    """Initialize in the effective output domain of the input embedding layer."""
    embedding = model.get_input_embeddings()
    if method == "prefix_embedding":
        marker = embedding(
            torch.tensor([marker_token_id], device=embedding.weight.device)
        )[0].float()
        initial = marker.view(1, 1, -1).expand_as(adapter.scene_embeddings)
        adapter.scene_embeddings.copy_(initial.to(adapter.scene_embeddings))
        target_norm = float(marker.norm().item())
    elif method in {"unscaled_normal", "matched_norm_normal", "half_mean_norm_normal"}:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        initial = torch.randn(adapter.scene_embeddings.shape, generator=generator)
        if method != "unscaled_normal":
            norms: list[torch.Tensor] = []
            chunk_size = 4096
            for start in range(0, embedding.weight.shape[0], chunk_size):
                stop = min(start + chunk_size, embedding.weight.shape[0])
                ids = torch.arange(start, stop, device=embedding.weight.device)
                norms.append(embedding(ids).float().norm(dim=-1).cpu())
            row_norms = torch.cat(norms)
            row_norms = row_norms[torch.isfinite(row_norms) & (row_norms > 0)]
            if not row_norms.numel():
                raise RuntimeError(
                    "input embedding table has no finite positive row norms"
                )
            if method == "matched_norm_normal":
                target_norm = float(row_norms.median().item())
            else:
                target_norm = 0.5 * float(row_norms.mean().item())
            initial *= target_norm / initial.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            target_norm = float(initial.norm(dim=-1).mean().item())
        adapter.scene_embeddings.copy_(initial.to(adapter.scene_embeddings))
    else:
        raise ValueError(f"unsupported prompt initialization: {method}")
    adapter.metadata.update(
        {
            "init_method": method,
            "init_seed": seed,
            "init_row_norm_mean": float(
                adapter.scene_embeddings.float().norm(dim=-1).mean()
            ),
            "init_target_norm": target_norm,
        }
    )


def visual_orthogonality_loss(
    embeddings: torch.Tensor, num_direct_tokens: int
) -> torch.Tensor:
    visual = embeddings[:, num_direct_tokens:].float()
    if visual.shape[1] < 2:
        return visual.sum() * 0.0
    normalized = torch.nn.functional.normalize(visual, dim=-1)
    similarity = normalized @ normalized.transpose(-1, -2)
    off_diagonal = ~torch.eye(
        visual.shape[1], dtype=torch.bool, device=visual.device
    ).unsqueeze(0)
    return similarity.masked_select(off_diagonal).square().mean()


def replace_prefix_embeddings(
    model: nn.Module,
    input_ids: torch.Tensor,
    scene_embeddings: torch.Tensor,
    marker_token_id: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace the first N valid marker-token embeddings in every row."""
    embedding_layer = model.get_input_embeddings()
    with torch.no_grad():
        token_embeddings = embedding_layer(input_ids)
    return replace_prefix_embeddings_in_output(
        token_embeddings,
        input_ids,
        scene_embeddings,
        marker_token_id,
        attention_mask,
    )


def replace_prefix_embeddings_in_output(
    token_embeddings: torch.Tensor,
    input_ids: torch.Tensor,
    scene_embeddings: torch.Tensor,
    marker_token_id: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace prompt positions in an already-computed embedding output.

    This split lets FSDP compute embeddings from inside its root forward before
    prompt replacement. Calling an auto-wrapped embedding child directly before
    the root FSDP forward incorrectly initialises that child as an FSDP root.
    """
    if token_embeddings.shape[:2] != input_ids.shape:
        raise ValueError("token embedding shape does not match input_ids")
    token_embeddings = token_embeddings.clone()
    scene_embeddings = scene_embeddings.to(token_embeddings)
    if scene_embeddings.shape[0] != input_ids.shape[0]:
        raise ValueError("scene embedding batch size does not match input_ids")
    num_tokens = scene_embeddings.shape[1]
    valid = (
        attention_mask.bool()
        if attention_mask is not None
        else torch.ones_like(input_ids, dtype=torch.bool)
    )
    for row in range(input_ids.shape[0]):
        positions = torch.nonzero(
            (input_ids[row] == marker_token_id) & valid[row], as_tuple=False
        ).flatten()
        if positions.numel() < num_tokens:
            raise ValueError(
                f"row {row} has {positions.numel()} valid marker tokens; expected {num_tokens}"
            )
        token_embeddings[row, positions[:num_tokens]] = scene_embeddings[row]
    return token_embeddings


def marker_token(processor, marker: str, num_tokens: int) -> tuple[int, str]:
    """Check that each repeated visual placeholder still maps to the same single token."""
    marker_text = marker * num_tokens
    ids = processor.tokenizer(marker_text, add_special_tokens=False).input_ids
    if len(ids) != num_tokens or len(set(ids)) != 1:
        raise ValueError(
            f"marker must encode as {num_tokens} identical tokens; got {ids}"
        )
    return int(ids[0]), marker_text
