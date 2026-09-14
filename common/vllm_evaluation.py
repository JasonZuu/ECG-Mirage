"""VPT inference with vLLM, preserving visual routing and the int64 KV address fix."""

from __future__ import annotations
import base64
import hashlib
import json
import logging
import os
import time
from io import BytesIO
from pathlib import Path
from typing import Any
import torch
from common import ECGDataset, atomic_json, close_images, load_config
from common.metrics import (
    CONDITIONS,
    aggregate_metrics,
    paired_condition_summary,
    score_prediction,
)
from vpt.method import load_adapter as load_visual_prompt_adapter

LOGGER = logging.getLogger("ecg_tuning.vllm_evaluation")
METHOD_MODES = {"visual_prompt_tuning": "vpt_sft", "visual_prompt_dpo": "vpt_dpo"}
LEGACY_MODE_ALIASES = {"frozen": "original", "vpt": "vpt_sft"}
VPT_BACKEND_SEMANTICS = "exact ECG VPT routing: FlexAttention restricts visual-prompt keys to visual-prompt/image queries and recurrent token mixers bypass visual prompts"
BACKEND_SEMANTICS = {
    "original": "vLLM base-model inference",
    "vpt_sft": VPT_BACKEND_SEMANTICS,
    "vpt_dpo": VPT_BACKEND_SEMANTICS,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def serialized_prompt_embeds(tensor: torch.Tensor) -> str:
    buffer = BytesIO()
    torch.save(tensor.detach().float().cpu(), buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _prompt_embed_token_id(model_path: str) -> int:
    from transformers import AutoTokenizer
    from vllm.entrypoints.chat_utils import PROMPT_EMBEDS_PLACEHOLDER_TOKEN

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [PROMPT_EMBEDS_PLACEHOLDER_TOKEN]}
    )
    token_ids = tokenizer.encode(
        PROMPT_EMBEDS_PLACEHOLDER_TOKEN, add_special_tokens=False
    )
    if len(token_ids) != 1:
        raise RuntimeError(
            f"{PROMPT_EMBEDS_PLACEHOLDER_TOKEN!r} maps to {token_ids}; expected one ID"
        )
    return int(token_ids[0])


def vllm_messages(
    item: dict[str, Any],
    prompt_data: str | None,
    prompt_placement: str = "user_before_image",
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if prompt_data is not None and prompt_placement == "prefix":
        messages.append(
            {
                "role": "system",
                "content": [{"type": "prompt_embeds", "data": prompt_data}],
            }
        )
    if item.get("system_text"):
        messages.append({"role": "system", "content": item["system_text"]})
    content: list[dict[str, Any]] = []
    if prompt_data is not None and prompt_placement == "user_before_image":
        content.append({"type": "prompt_embeds", "data": prompt_data})
    elif prompt_data is not None and prompt_placement != "prefix":
        raise ValueError(f"unsupported prompt placement: {prompt_placement}")
    content.extend(
        ({"type": "image_pil", "image_pil": image} for image in item.get("images", []))
    )
    content.append({"type": "text", "text": item["user_text"]})
    messages.append({"role": "user", "content": content})
    return messages


def _condition_files(evaluation_dir: Path, task: str, split: str) -> dict[str, Path]:
    files = {
        condition: evaluation_dir / f"{task}_{split}_{condition}.jsonl"
        for condition in CONDITIONS
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing evaluation files: {missing}")
    return files


def _load_datasets(
    evaluation_dir: Path, task: str, split: str, max_samples: int
) -> dict[str, ECGDataset]:
    datasets = {
        condition: ECGDataset(path, max_samples=max_samples)
        for condition, path in _condition_files(evaluation_dir, task, split).items()
    }
    ids = {
        condition: [record["id"] for record in dataset.records]
        for condition, dataset in datasets.items()
    }
    if any((values != ids["correct"] for values in ids.values())):
        raise ValueError("condition datasets must have identical ordered sample ids")
    for condition, dataset in datasets.items():
        if dataset.unique_tasks != [task]:
            raise ValueError(f"{condition} dataset tasks do not match {task!r}")
    return datasets


def _adapter_weights(method: str, adapter_path: Path) -> Path:
    if adapter_path.is_file():
        path = adapter_path
    else:
        path = adapter_path / "adapter_model.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_existing(
    path: Path, resume: bool, task: str, mode: str
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if not resume:
        raise FileExistsError(f"output exists; pass --resume: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("backend") != "vllm":
        raise ValueError(f"cannot resume non-vLLM output: {path}")
    if payload.get("backend_semantics") != BACKEND_SEMANTICS[mode]:
        raise ValueError(f"cannot resume output with different semantics: {path}")
    actual_mode = LEGACY_MODE_ALIASES.get(payload.get("method"), payload.get("method"))
    if actual_mode != mode:
        raise ValueError(f"cannot resume output for a different method: {path}")
    records = payload.get("predictions", [])
    for record in records:
        score_prediction(record, task)
    return records


def compare_modes(
    paired: dict[str, dict[str, Any]], adapter_mode: str = "vpt_sft"
) -> dict[str, Any]:
    normalized = {
        LEGACY_MODE_ALIASES.get(mode, mode): values for mode, values in paired.items()
    }
    required = {"original", adapter_mode}
    if not required.issubset(normalized):
        return {"status": "incomplete", "available_modes": sorted(normalized)}
    result: dict[str, Any] = {"status": "complete"}
    for condition in CONDITIONS:
        result[f"{adapter_mode}_minus_original_{condition}_accuracy"] = (
            normalized[adapter_mode]["condition_accuracy"][condition]
            - normalized["original"]["condition_accuracy"][condition]
        )
    result["image_sensitivity_difference_in_differences"] = (
        normalized[adapter_mode]["correct_minus_mismatched_accuracy"]
        - normalized["original"]["correct_minus_mismatched_accuracy"]
    )
    return result


def evaluate_vllm(
    *,
    config_path: Path,
    adapter_path: Path,
    evaluation_dir: Path,
    output_dir: Path,
    task: str,
    split: str = "validation",
    max_samples: int = 0,
    max_model_len: int = 65536,
    max_tokens: int = 2048,
    max_num_batched_tokens: int = 0,
    max_num_seqs: int = 0,
    request_batch_size: int = 0,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.92,
    resume: bool = False,
    include_original: bool = False,
    conditions: tuple[str, ...] | None = None,
    enforce_eager: bool = False,
) -> dict[str, Any]:
    if max_model_len <= 0 or not 0 < max_tokens < max_model_len:
        raise ValueError("require 0 < max_tokens < max_model_len")
    if max_num_batched_tokens < 0:
        raise ValueError("max_num_batched_tokens must be non-negative")
    if max_num_seqs < 0:
        raise ValueError("max_num_seqs must be non-negative")
    if request_batch_size < 0:
        raise ValueError("request_batch_size must be non-negative")
    if tensor_parallel_size <= 0 or not 0 < gpu_memory_utilization <= 1:
        raise ValueError("invalid vLLM resource settings")
    effective_max_num_batched_tokens = max_num_batched_tokens or None
    selected_conditions = tuple(conditions or CONDITIONS)
    if not selected_conditions or any(
        (condition not in CONDITIONS for condition in selected_conditions)
    ):
        raise ValueError(f"invalid conditions: {selected_conditions}")
    config_path = config_path.expanduser().resolve()
    adapter_path = adapter_path.expanduser().resolve()
    evaluation_dir = evaluation_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    method = str(config["method"])
    if method not in METHOD_MODES:
        raise ValueError(f"unsupported tuning method: {method}")
    mode = METHOD_MODES[method]
    modes = (["original"] if include_original else []) + [mode]
    datasets = _load_datasets(evaluation_dir, task, split, max_samples)
    base_model_path = str(Path(config["model"]["name_or_path"]).expanduser().resolve())
    weights_path = _adapter_weights(method, adapter_path)
    model_path = base_model_path
    prompt_data: str | None = None
    prompt_placement = "user_before_image"
    chat_template: str | None = None
    routing: dict[str, Any] = {"kind": "standard_vllm"}
    adapter = load_visual_prompt_adapter(adapter_path)
    prompt_config = config["visual_prompt_tuning"]
    if adapter.scene_names != [task]:
        raise ValueError(
            f"adapter scenes {adapter.scene_names!r} do not match {task!r}"
        )
    if adapter.num_tokens != int(prompt_config["num_tokens"]):
        raise ValueError("adapter token count does not match config")
    if str(prompt_config["placement"]) != "user_before_image":
        raise ValueError("VPT requires user_before_image placement")
    prompt_data = serialized_prompt_embeds(adapter.get_embeddings([task])[0])
    routing = {
        "kind": "exact_visual_prompt",
        "attention_backend": "FLEX_ATTENTION",
        "flex_prefill_kv_addressing": "int64",
        "num_direct_tokens": int(prompt_config["num_direct_tokens"]),
        "num_visual_tokens": int(prompt_config["num_visual_tokens"]),
        "prompt_embed_token_id": _prompt_embed_token_id(base_model_path),
        "no_image_supported": True,
    }
    max_image_ranges = max(
        1,
        max(
            (
                len(record["image_paths"])
                for dataset in datasets.values()
                for record in dataset.records
            )
        ),
    )
    routing["max_image_ranges"] = max_image_ranges
    manifest = {
        "experiment": "exp2-comparison",
        "status": "running",
        "backend": "vllm",
        "backend_semantics": {name: BACKEND_SEMANTICS[name] for name in modes},
        "request_submission": "all_pending"
        if request_batch_size == 0
        else "fixed_size_batches",
        "scheduler_batching": "bounded_vllm",
        "base_model": base_model_path,
        "inference_model": model_path,
        "task": task,
        "split": split,
        "samples_per_condition": len(datasets["correct"]),
        "conditions": list(selected_conditions),
        "modes": modes,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "adapter": str(adapter_path),
        "adapter_weights": str(weights_path),
        "adapter_sha256": sha256_file(weights_path),
        "max_model_len": max_model_len,
        "max_tokens": max_tokens,
        "max_num_batched_tokens": effective_max_num_batched_tokens,
        "max_num_seqs": max_num_seqs or None,
        "request_batch_size": request_batch_size or None,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": enforce_eager
        or method in {"visual_prompt_tuning", "visual_prompt_dpo"},
        "routing": routing,
        "evaluation_files": {
            name: str(path)
            for name, path in _condition_files(evaluation_dir, task, split).items()
        },
    }
    atomic_json(output_dir / "data_manifest.json", manifest)
    from vllm import LLM, SamplingParams

    engine_kwargs: dict[str, Any] = {
        "model": model_path,
        "tokenizer": model_path,
        "trust_remote_code": bool(config["model"]["trust_remote_code"]),
        "dtype": str(config["model"]["dtype"]),
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": enforce_eager
        or method in {"visual_prompt_tuning", "visual_prompt_dpo"},
        "block_size": 512,
        "max_model_len": max_model_len,
        "enable_chunked_prefill": False,
        "limit_mm_per_prompt": {"image": max_image_ranges},
        "seed": int(config["training"]["seed"]),
    }
    if max_num_batched_tokens:
        engine_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if max_num_seqs:
        engine_kwargs["max_num_seqs"] = max_num_seqs
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vpt.vllm_routing import CUSTOM_ARCHITECTURE, register_visual_prompt_model

    register_visual_prompt_model()
    engine_kwargs.update(
        {
            "worker_extension_cls": "vpt.vllm_routing.ECGVisualPromptWorkerExtension",
            "attention_backend": "FLEX_ATTENTION",
            "attention_config": {"flex_attn_block_m": 16, "flex_attn_block_n": 16},
            "enable_prompt_embeds": True,
            "enforce_eager": True,
            "hf_overrides": {
                "architectures": [CUSTOM_ARCHITECTURE],
                "is_mm_prefix_lm": True,
                "ecg_vpt_n_direct_tokens": routing["num_direct_tokens"],
                "ecg_vpt_n_visual_tokens": routing["num_visual_tokens"],
                "ecg_vpt_prompt_embed_token_id": routing["prompt_embed_token_id"],
                "ecg_vpt_max_image_ranges": max_image_ranges,
            },
        }
    )
    llm = LLM(**engine_kwargs)
    sampling = SamplingParams(
        temperature=0.0, max_tokens=max_tokens, seed=int(config["training"]["seed"])
    )
    started = time.time()
    all_records: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for current_mode in modes:
        mode_records: dict[str, list[dict[str, Any]]] = {}
        use_adapter = current_mode != "original"
        for condition in selected_conditions:
            output_path = output_dir / f"{current_mode}_{condition}.json"
            records = _load_existing(output_path, resume, task, current_mode)
            completed = {str(record["id"]) for record in records}
            ordered_ids = [str(record["id"]) for record in datasets[condition].records]
            unexpected = completed - set(ordered_ids)
            if unexpected:
                raise ValueError(
                    f"resumed {condition} output has unknown ids: {sorted(unexpected)[:5]}"
                )
            indices = [
                index
                for index, sample_id in enumerate(ordered_ids)
                if sample_id not in completed
            ]
            submission_batch_size = (
                len(indices) if request_batch_size == 0 else request_batch_size
            )
            condition_started = time.time()
            LOGGER.info(
                "mode=%s condition=%s pending=%d total=%d submission_batch=%s",
                current_mode,
                condition,
                len(indices),
                len(ordered_ids),
                "all" if request_batch_size == 0 else request_batch_size,
            )
            for offset in range(0, len(indices), max(1, submission_batch_size)):
                batch_indices = indices[offset : offset + submission_batch_size]
                items = [datasets[condition][index] for index in batch_indices]
                conversations = [
                    vllm_messages(
                        item, prompt_data if use_adapter else None, prompt_placement
                    )
                    for item in items
                ]
                try:
                    requests = llm.chat(
                        conversations,
                        sampling_params=sampling,
                        use_tqdm=True,
                        chat_template=chat_template if use_adapter else None,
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
                    if prompt_tokens + generated_tokens > max_model_len:
                        raise RuntimeError("vLLM output exceeded max_model_len")
                    record = {
                        "id": item["id"],
                        "task": task,
                        "condition": condition,
                        "method": current_mode,
                        "prediction": candidate.text.strip(),
                        "reference": item["assistant_text"],
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": generated_tokens,
                        "finish_reason": candidate.finish_reason,
                    }
                    score_prediction(record, task)
                    records.append(record)
                atomic_json(
                    output_path,
                    {
                        "status": "running",
                        "experiment": "exp2-comparison",
                        "backend": "vllm",
                        "backend_semantics": BACKEND_SEMANTICS[current_mode],
                        "method": current_mode,
                        "condition": condition,
                        "metrics": aggregate_metrics(records, task),
                        "elapsed_seconds": time.time() - condition_started,
                        "predictions": records,
                    },
                )
            order = {sample_id: index for index, sample_id in enumerate(ordered_ids)}
            records.sort(key=lambda record: order[str(record["id"])])
            if len(records) != len(ordered_ids):
                raise RuntimeError(
                    f"{condition} produced {len(records)} / {len(ordered_ids)} records"
                )
            atomic_json(
                output_path,
                {
                    "status": "complete",
                    "experiment": "exp2-comparison",
                    "backend": "vllm",
                    "backend_semantics": BACKEND_SEMANTICS[current_mode],
                    "method": current_mode,
                    "condition": condition,
                    "metrics": aggregate_metrics(records, task),
                    "elapsed_seconds": time.time() - condition_started,
                    "predictions": records,
                },
            )
            mode_records[condition] = records
        all_records[current_mode] = mode_records
    paired = (
        {
            name: paired_condition_summary(records)
            for name, records in all_records.items()
        }
        if set(selected_conditions) == set(CONDITIONS)
        else {}
    )
    summary = {
        "status": "complete",
        "experiment": "exp2-comparison",
        "backend": "vllm",
        "backend_semantics": {name: BACKEND_SEMANTICS[name] for name in all_records},
        "model": model_path,
        "task": task,
        "split": split,
        "max_model_len": max_model_len,
        "max_tokens": max_tokens,
        "max_num_batched_tokens": effective_max_num_batched_tokens,
        "max_num_seqs": max_num_seqs or None,
        "request_batch_size": request_batch_size or None,
        "routing": routing,
        "elapsed_seconds": time.time() - started,
        "metrics": {
            name: {
                condition: aggregate_metrics(records, task)
                for condition, records in values.items()
            }
            for name, values in all_records.items()
        },
        "paired": paired,
        "mode_comparison": compare_modes(paired, mode),
    }
    atomic_json(output_dir / "summary.json", summary)
    atomic_json(output_dir / "data_manifest.json", {**manifest, "status": "complete"})
    return summary


