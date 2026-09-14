#!/usr/bin/env python
"""Run staged training with a fixed plan, validation Macro F1 selection and patience of three."""

import argparse
import json
import math
from pathlib import Path

from common import ECGDataset, ECGPreferenceDataset, atomic_json, load_config
from common.metrics import parse_task_answer
from common.sampling import (
    NonEmptyDistributedBatchSampler,
    multiple_choice_nonempty_flags,
)
from common.selection import ROOT, digest, read_json, run
from common.evaluation import verify_selected_adapter


def read_records(path):
    """Read JSONL, retaining subject identifiers to check split separation."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(config_path, task, gpus, validation_dir, steps=None, gpu_util=0.6):
    """Count steps with the training dataset and sampler without loading the model or using a GPU."""
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("GPU IDs must be nonempty and unique")
    if not 0 < gpu_util < 1:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    config = load_config(config_path)
    config.pop("_config_path", None)
    training, data = config["training"], config["data"]
    stage = Path(training["output_dir"]).resolve().parent
    training["output_dir"] = str(stage / "training")
    train_path = Path(data["train_file"]).resolve()
    data["train_file"] = str(train_path)
    dataset_class = (
        ECGPreferenceDataset if config["method"] == "visual_prompt_dpo" else ECGDataset
    )
    dataset = dataset_class(
        train_path,
        image_root=data["image_root"],
        max_samples=int(data["max_train_samples"]),
    )
    if dataset.unique_tasks != [task]:
        raise ValueError("training task differs from requested task")
    source_path = validation_dir.resolve() / f"{task}_validation_correct.jsonl"
    source = read_records(source_path)
    validation = ECGDataset(source_path)
    if validation.unique_tasks != [task] or len(source) < len(gpus):
        raise ValueError("validation task mismatch or fewer records than GPUs")
    train_records = read_records(train_path)
    train_ids = [str(row["id"]) for row in train_records]
    val_ids = [str(row["id"]) for row in source]
    if len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise ValueError("duplicate sample IDs")
    if set(train_ids) & set(val_ids):
        raise ValueError("training and validation IDs overlap")
    # Check patient overlap when identifiers are available; missing identifiers cannot establish separation.
    subjects_checked = all(
        row.get("subject_id") is not None for row in train_records + source
    )
    if subjects_checked:
        if {str(row["subject_id"]) for row in train_records} & {
            str(row["subject_id"]) for row in source
        }:
            raise ValueError("training and validation subjects overlap")
    n_gpu, batch = len(gpus), int(training["batch_size"])
    if training["multiple_choice_nonempty_per_batch"] and task == "multiple_choice":
        sampler = NonEmptyDistributedBatchSampler(
            multiple_choice_nonempty_flags(dataset.records),
            batch_size=batch,
            world_size=n_gpu,
            seed=int(training["seed"]),
            min_nonempty_per_global_batch=int(
                training.get(
                    "min_nonempty_per_global_batch",
                    n_gpu if training.get("multiple_choice_oversample_nonempty") else 1,
                )
            ),
            label_sets=[
                parse_task_answer(row["assistant_text"], task)
                for row in dataset.records
            ]
            if training.get("multiple_choice_balance_labels")
            else None,
        )
        batches = len(sampler)
    else:
        batches = math.ceil(math.ceil(len(dataset) / n_gpu) / batch)
    total = int(training["max_steps"]) or math.ceil(
        float(training["epochs"])
        * math.ceil(batches / int(training["gradient_accumulation_steps"]))
    )
    selected_steps = sorted(
        set(
            [
                step
                for step in (
                    steps or [250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
                )
                if 0 < step < total
            ]
            + [total]
        )
    )
    if total <= 0 or (steps and any(step <= 0 or step > total for step in steps)):
        raise ValueError("validation steps must be within the training budget")
    # Hash initial weights and check them before resuming to detect replaced adapters.
    initialization = {}
    for key, value in [
        ("policy", training.get("resume_adapter")),
        ("reference", config["visual_prompt_dpo"].get("reference_adapter")),
    ]:
        if value:
            adapter = Path(value).resolve()
            initialization[key] = {
                "path": str(adapter),
                "sha256": digest(adapter / "adapter_model.pt"),
            }
            if (adapter.parent / "selection.json").exists():
                verify_selected_adapter(adapter.parent, adapter / "adapter_model.pt")
    if (
        config["method"] == "visual_prompt_dpo"
        and config["visual_prompt_dpo"]["reference_initialization"] == "adapter"
    ):
        if initialization.get("policy") != initialization.get("reference"):
            raise ValueError(
                "full VPT-DPO must initialize policy and reference from the same SFT adapter"
            )
    plan = {
        "config": config,
        "task": task,
        "gpus": gpus,
        "method": "vpt-dpo" if config["method"] == "visual_prompt_dpo" else "vpt-sft",
        "validation_steps": selected_steps,
        "total_steps": total,
        "selection_metric": "macro_f1",
        "tie_break": "earliest_step",
        "gpu_memory_utilization": gpu_util,
        "train_sha256": digest(train_path),
        "validation_sha256": digest(source_path),
        "initialization": initialization,
        "subjects_checked": subjects_checked,
    }
    stage.mkdir(parents=True, exist_ok=True)
    plan_path = stage / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("existing plan differs; use a new output directory")
    # Resolve image paths before moving validation shards so their meaning remains unchanged.
    for row, normalized in zip(source, validation.records):
        row["id"] = str(row["id"])
        row["images"] = [str(path) for path in normalized["image_paths"]]
    for rank in range(n_gpu):
        shard = stage / "validation_inputs" / f"rank{rank}"
        shard.mkdir(parents=True, exist_ok=True)
        content = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in source[rank::n_gpu]
        )
        # The loader requires three files; only correct is evaluated, so the others are placeholders.
        for condition in ("correct", "mismatched", "no_image"):
            (shard / f"{task}_validation_{condition}.jsonl").write_text(content)
    atomic_json(plan_path, plan)
    atomic_json(stage / "config.json", config)
    return stage, plan, source


def main():
    """Run from the standalone repository root; all default paths are relative to it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--task", choices=["binary_classification", "multiple_choice"], required=True
    )
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--validation-steps", type=int, nargs="+")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("run this command from the repository root")
    stage, plan, source = prepare(
        args.config,
        args.task,
        [int(value) for value in args.gpus.split(",")],
        args.validation_dir,
        args.validation_steps,
        args.gpu_memory_utilization,
    )
    print(
        json.dumps(
            {
                "stage": str(stage),
                "steps": plan["validation_steps"],
                "subjects_checked": plan["subjects_checked"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.prepare_only:
        return
    if (stage / "selection.json").exists() and read_json(stage / "selection.json")[
        "status"
    ] == "complete":
        verify_selected_adapter(stage, stage / "adapter/adapter_model.pt")
        print("Selected adapter is already complete; no training started.")
        return
    run(stage, plan, source)


if __name__ == "__main__":
    main()
