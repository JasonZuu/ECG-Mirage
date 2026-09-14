"""Utilities for validation sharding, merging and selected-adapter verification."""

import hashlib
import json


def merge_predictions(parts, ordered_ids):
    """Reject duplicate or missing samples and restore the original test order."""
    merged = {}
    for part in parts:
        for record in part:
            if record["id"] in merged:
                raise ValueError(f"duplicate prediction: {record['id']}")
            merged[record["id"]] = record
    if set(merged) != set(ordered_ids):
        raise ValueError("merged predictions do not match the full test split")
    return [merged[sample_id] for sample_id in ordered_ids]


def verify_selected_adapter(stage, weights):
    """Verify that final weights match the checkpoint selected by full-validation Macro F1."""
    selection = json.loads((stage / "selection.json").read_text())
    if selection["status"] != "complete":
        raise ValueError("checkpoint selection incomplete")
    best = max(
        selection["evaluated"],
        key=lambda row: (row["metrics"]["macro_f1"], -row["step"]),
    )
    metadata = json.loads((stage / "adapter/training_metadata.json").read_text())
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if (
        best != selection["best"]
        or metadata["global_step"] != best["step"]
        or digest != best["adapter_sha256"]
    ):
        raise ValueError("final adapter does not match the selected checkpoint")
