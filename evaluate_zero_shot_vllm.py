#!/usr/bin/env python
"""Evaluate an untuned multimodal model on paired ECG test conditions with vLLM."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from common import ECGDataset, atomic_json, close_images
from common.metrics import (
    CONDITIONS,
    aggregate_metrics,
    paired_condition_summary,
    score_prediction,
)
from common.vllm_evaluation import sha256_file, vllm_messages


LOGGER = logging.getLogger("ecg_tuning.zero_shot_vllm")
EXPERIMENT = "exp1_zero-shot-eval"
BACKEND_SEMANTICS = "vLLM base-model zero-shot inference"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--task",
        required=True,
        choices=("binary_classification", "multiple_choice"),
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=CONDITIONS,
        default=list(CONDITIONS),
        help="Condition subset to run; separate processes may safely run disjoint subsets.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=65_536)
    parser.add_argument("--max-tokens", type=int, default=2_048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--request-batch-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--execution-note", default="")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def condition_files(evaluation_dir: Path, task: str, split: str) -> dict[str, Path]:
    files = {
        condition: evaluation_dir / f"{task}_{split}_{condition}.jsonl"
        for condition in CONDITIONS
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing evaluation files: {missing}")
    return files


def load_paired_datasets(
    evaluation_dir: Path,
    task: str,
    split: str,
    max_samples: int,
) -> tuple[dict[str, ECGDataset], dict[str, Path]]:
    files = condition_files(evaluation_dir, task, split)
    datasets = {
        condition: ECGDataset(path, max_samples=max_samples)
        for condition, path in files.items()
    }
    ids = {
        condition: [str(record["id"]) for record in dataset.records]
        for condition, dataset in datasets.items()
    }
    if any(values != ids["correct"] for values in ids.values()):
        raise ValueError("condition datasets must have identical ordered sample ids")
    for condition, dataset in datasets.items():
        if dataset.unique_tasks != [task]:
            raise ValueError(f"{condition} dataset tasks do not match {task!r}")
    return datasets, files


def load_existing_predictions(
    path: Path,
    *,
    resume: bool,
    model: str,
    task: str,
    condition: str,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if not resume:
        raise FileExistsError(f"output exists; pass --resume: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "experiment": EXPERIMENT,
        "backend": "vllm",
        "backend_semantics": BACKEND_SEMANTICS,
        "model": model,
        "task": task,
        "condition": condition,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"cannot resume {path}: {key} does not match")
    predictions = payload.get("predictions", [])
    if not isinstance(predictions, list):
        raise TypeError(f"predictions must be a list: {path}")
    seen: set[str] = set()
    for record in predictions:
        sample_id = str(record["id"])
        if sample_id in seen:
            raise ValueError(f"duplicate resumed sample id {sample_id!r}: {path}")
        score_prediction(record, task)
        seen.add(sample_id)
    return predictions


def prediction_payload(
    *,
    status: str,
    model: str,
    model_name: str,
    task: str,
    condition: str,
    elapsed_seconds: float,
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "status": status,
        "experiment": EXPERIMENT,
        "backend": "vllm",
        "backend_semantics": BACKEND_SEMANTICS,
        "method": "zero_shot",
        "model": model,
        "model_name": model_name,
        "task": task,
        "condition": condition,
        "metrics": aggregate_metrics(predictions, task) if predictions else None,
        "elapsed_seconds": elapsed_seconds,
        "predictions": predictions,
    }


def main() -> None:
    args = arguments()
    selected_conditions = tuple(dict.fromkeys(args.conditions))
    if args.max_samples < 0:
        raise ValueError("--max-samples must be non-negative")
    if args.max_model_len <= 0 or not 0 < args.max_tokens < args.max_model_len:
        raise ValueError("require 0 < max_tokens < max_model_len")
    if args.max_num_batched_tokens < 0:
        raise ValueError("--max-num-batched-tokens must be non-negative")
    if args.tensor_parallel_size <= 0:
        raise ValueError("--tensor-parallel-size must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    if args.request_batch_size < 0:
        raise ValueError("--request-batch-size must be non-negative")

    model_path = args.model.expanduser().resolve()
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    model = str(model_path)
    evaluation_dir = args.evaluation_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets, files = load_paired_datasets(
        evaluation_dir,
        args.task,
        args.split,
        args.max_samples,
    )
    sample_count = len(datasets["correct"])
    manifest = {
        "status": "running",
        "experiment": EXPERIMENT,
        "backend": "vllm",
        "backend_semantics": BACKEND_SEMANTICS,
        "method": "zero_shot",
        "model": model,
        "model_name": args.model_name,
        "model_config_sha256": sha256_file(config_path),
        "task": args.task,
        "split": args.split,
        "samples_per_condition": sample_count,
        "conditions": list(CONDITIONS),
        "execution_note": args.execution_note or None,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "request_batch_size": args.request_batch_size,
        "seed": args.seed,
        "enforce_eager": args.enforce_eager,
        "disable_custom_all_reduce": args.disable_custom_all_reduce,
        "evaluation_files": {condition: str(path) for condition, path in files.items()},
    }
    atomic_json(output_dir / "data_manifest.json", manifest)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tokenizer=model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        block_size=512,
        max_model_len=args.max_model_len,
        **(
            {"max_num_batched_tokens": args.max_num_batched_tokens}
            if args.max_num_batched_tokens
            else {}
        ),
        limit_mm_per_prompt={"image": 1},
        seed=args.seed,
        enforce_eager=args.enforce_eager,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    started = time.time()
    all_records: dict[str, list[dict[str, Any]]] = {}
    for condition in selected_conditions:
        output_path = output_dir / f"{condition}.json"
        records = load_existing_predictions(
            output_path,
            resume=args.resume,
            model=model,
            task=args.task,
            condition=condition,
        )
        completed_ids = {str(record["id"]) for record in records}
        ordered_ids = [str(record["id"]) for record in datasets[condition].records]
        valid_ids = set(ordered_ids)
        unexpected = completed_ids - valid_ids
        if unexpected:
            raise ValueError(
                f"resumed {condition} output has unknown ids: {sorted(unexpected)[:5]}"
            )
        indices = [
            index
            for index, sample_id in enumerate(ordered_ids)
            if sample_id not in completed_ids
        ]
        condition_started = time.time()
        LOGGER.info(
            "model=%s task=%s condition=%s pending=%d total=%d",
            args.model_name,
            args.task,
            condition,
            len(indices),
            sample_count,
        )
        # Zero submits all pending requests together and leaves scheduling to vLLM.
        request_batch_size = args.request_batch_size or max(1, len(indices))
        for offset in range(0, len(indices), request_batch_size):
            batch_indices = indices[offset : offset + request_batch_size]
            items = [datasets[condition][index] for index in batch_indices]
            conversations = [vllm_messages(item, None) for item in items]
            try:
                requests = llm.chat(
                    conversations,
                    sampling_params=sampling,
                    use_tqdm=True,
                    chat_template_kwargs={"enable_thinking": False},
                )
            finally:
                close_images(items)
            if len(requests) != len(items):
                raise RuntimeError("vLLM returned a different number of requests")
            for item, request in zip(items, requests):
                candidate = request.outputs[0]
                prompt_tokens = len(request.prompt_token_ids)
                generated_tokens = len(candidate.token_ids)
                if prompt_tokens + generated_tokens > args.max_model_len:
                    raise RuntimeError("vLLM output exceeded max_model_len")
                record = {
                    "id": item["id"],
                    "task": args.task,
                    "condition": condition,
                    "method": "zero_shot",
                    "prediction": candidate.text.strip(),
                    "reference": item["assistant_text"],
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated_tokens,
                    "finish_reason": candidate.finish_reason,
                }
                score_prediction(record, args.task)
                records.append(record)
            elapsed = time.time() - condition_started
            atomic_json(
                output_path,
                prediction_payload(
                    status="running",
                    model=model,
                    model_name=args.model_name,
                    task=args.task,
                    condition=condition,
                    elapsed_seconds=elapsed,
                    predictions=records,
                ),
            )

        order = {sample_id: index for index, sample_id in enumerate(ordered_ids)}
        records.sort(key=lambda record: order[str(record["id"])])
        if len(records) != sample_count:
            raise RuntimeError(
                f"{condition} produced {len(records)} / {sample_count} records"
            )
        atomic_json(
            output_path,
            prediction_payload(
                status="complete",
                model=model,
                model_name=args.model_name,
                task=args.task,
                condition=condition,
                elapsed_seconds=time.time() - condition_started,
                predictions=records,
            ),
        )
        all_records[condition] = records

    completed_records: dict[str, list[dict[str, Any]]] = {}
    for condition in CONDITIONS:
        output_path = output_dir / f"{condition}.json"
        if not output_path.is_file():
            break
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            break
        completed_records[condition] = load_existing_predictions(
            output_path,
            resume=True,
            model=model,
            task=args.task,
            condition=condition,
        )

    if len(completed_records) != len(CONDITIONS):
        print(
            json.dumps(
                {
                    "status": "partial",
                    "completed_conditions": list(completed_records),
                    "requested_conditions": list(selected_conditions),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    summary = {
        "status": "complete",
        "experiment": EXPERIMENT,
        "backend": "vllm",
        "backend_semantics": BACKEND_SEMANTICS,
        "method": "zero_shot",
        "model": model,
        "model_name": args.model_name,
        "task": args.task,
        "split": args.split,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "elapsed_seconds": time.time() - started,
        "execution_note": args.execution_note or None,
        "metrics": {
            condition: aggregate_metrics(records, args.task)
            for condition, records in completed_records.items()
        },
        "paired": paired_condition_summary(completed_records),
    }
    atomic_json(output_dir / "summary.json", summary)
    atomic_json(output_dir / "data_manifest.json", {**manifest, "status": "complete"})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
