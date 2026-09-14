"""Staged VPT training, full validation, Macro F1 selection and early stopping with patience=3."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import torch
from common import atomic_json
from common.metrics import aggregate_metrics, parse_task_answer
from common.evaluation import merge_predictions

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    """Read a saved configuration or result."""
    return json.loads(path.read_text())


def digest(path):
    """Hash a file incrementally without loading the full training set into memory."""
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def best_checkpoint(rows):
    """Select by validation Macro F1 alone, keeping the earlier checkpoint on a tie."""
    if not rows:
        raise ValueError("no validated checkpoints")
    return max(rows, key=lambda row: (row["metrics"]["macro_f1"], -row["step"]))


def early_stopping_state(rows, patience=3):
    """Count distinct checkpoints in order; only a strict improvement resets patience."""
    best_score = float("-inf")
    best_step = previous_step = None
    bad_count = 0
    state = {
        "patience": patience,
        "min_delta": 0.0,
        "bad_checkpoint_count": 0,
        "triggered": False,
        "trigger_step": None,
        "best_step": None,
    }
    for row in rows:
        step, score = (row["step"], row["metrics"]["macro_f1"])
        if previous_step is not None and step <= previous_step:
            raise ValueError(
                "early stopping requires unique increasing checkpoint steps"
            )
        previous_step = step
        if score > best_score:
            best_score, best_step, bad_count = (score, step, 0)
        else:
            bad_count += 1
        state.update(bad_checkpoint_count=bad_count, best_step=best_step)
        if bad_count >= patience:
            state.update(triggered=True, trigger_step=step)
            break
    return state


def verified_metrics(parts, source, task):
    """Merge all predictions, verify each reference and recompute metrics; reject incomplete results."""
    predictions = merge_predictions(parts, [row["id"] for row in source])
    for prediction, record in zip(predictions, source):
        gold = parse_task_answer(record["messages"][-1]["content"], task)
        if parse_task_answer(prediction["reference"], task) != gold:
            raise ValueError(f"validation reference mismatch: {record['id']}")
    return (predictions, aggregate_metrics(predictions, task))


def validate(stage, plan, source, step, adapter):
    """After training releases the GPUs, evaluate one shard per GPU using native vLLM scheduling."""
    output = stage / "validation" / f"step_{step}"
    output.mkdir(parents=True, exist_ok=True)
    mode = plan["method"].replace("-", "_")
    modes = [mode]
    weight_name = "adapter_model.pt"
    weight_hash = digest(adapter / weight_name)
    cached_path = output / "result.json"
    predictions_path = output / f"{mode}_correct.json"
    if cached_path.exists() and predictions_path.exists():
        cached, payload = (read_json(cached_path), read_json(predictions_path))
        if (
            cached["step"] != step
            or cached["adapter_sha256"] != weight_hash
            or payload["status"] != "complete"
            or (payload["adapter_sha256"] != weight_hash)
        ):
            raise ValueError("cached validation checkpoint mismatch")
        _, metrics = verified_metrics([payload["predictions"]], source, plan["task"])
        if metrics != cached["metrics"] or metrics != payload["metrics"]:
            raise ValueError("cached validation metrics mismatch")
        return cached
    processes = []
    try:
        for rank, gpu in enumerate(plan["gpus"]):
            shard = output / f"rank{rank}"
            shard.mkdir(exist_ok=True)
            command = [
                sys.executable,
                "evaluate_vllm.py",
                "--config",
                str(stage / "config.json"),
                "--adapter",
                str(adapter),
                "--evaluation-dir",
                str(stage / "validation_inputs" / f"rank{rank}"),
                "--output-dir",
                str(shard),
                "--task",
                plan["task"],
                "--split",
                "validation",
                "--condition",
                "correct",
                "--max-model-len",
                "16384",
                "--max-tokens",
                "2048",
                "--request-batch-size",
                "0",
                "--gpu-memory-utilization",
                str(plan.get("gpu_memory_utilization", 0.6)),
                "--resume",
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with (shard / "console.log").open("a") as log:
                process = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            processes.append((process, shard))
        while any((process.poll() is None for process, _ in processes)):
            if any((process.poll() not in (None, 0) for process, _ in processes)):
                raise RuntimeError("validation shard failed; inspect rank console.log")
            time.sleep(10)
        if any((process.returncode != 0 for process, _ in processes)):
            raise RuntimeError("validation shard failed")
    finally:
        for process, shard in processes:
            if process.poll() is None:
                process.terminate()
            process.wait()
            (shard / "exitcode").write_text(str(process.returncode) + "\n")
    manifests = [read_json(shard / "data_manifest.json") for _, shard in processes]
    if any(
        (
            m["status"] != "complete" or m["adapter_sha256"] != weight_hash
            for m in manifests
        )
    ):
        raise ValueError("validation adapter hash or completion mismatch")
    metrics = {}
    for current in modes:
        parts = [read_json(shard / f"{current}_correct.json") for _, shard in processes]
        if any((part["status"] != "complete" for part in parts)):
            raise ValueError("incomplete validation predictions")
        predictions, metrics[current] = verified_metrics(
            [part["predictions"] for part in parts], source, plan["task"]
        )
        payload = {
            "status": "complete",
            "task": plan["task"],
            "split": "validation",
            "condition": "correct",
            "step": step,
            "method": current,
            "adapter_sha256": weight_hash,
            "metrics": metrics[current],
            "predictions": predictions,
        }
        atomic_json(output / f"{current}_correct.json", payload)
    result = {
        "step": step,
        "adapter": str(adapter),
        "adapter_sha256": weight_hash,
        "metrics": metrics[mode],
        "validation_predictions": str(output / f"{mode}_correct.json"),
    }
    atomic_json(output / "result.json", result)
    return result


def run(stage, plan, source):
    """Validate each candidate, stop after three non-improvements and export the best adapter while retaining final weights."""
    rows = []
    training = stage / "training"
    for step in plan["validation_steps"]:
        candidate = stage / "checkpoints" / f"step_{step}"
        adapter = candidate / "adapter"
        if not adapter.exists():
            atomic_json(
                stage / "status.json", {"phase": "training", "target_step": step}
            )
            config = json.loads(json.dumps(plan["config"]))
            checkpoint = training / "latest_checkpoint.pt"
            config["training"]["resume_checkpoint"] = checkpoint.exists()
            current_step = 0
            if checkpoint.exists():
                current_step = torch.load(
                    checkpoint, map_location="cpu", weights_only=True
                )["state"]["global_step"]
            if current_step > step:
                raise ValueError(
                    "missing historical candidate behind latest training checkpoint"
                )
            segment = stage / f"segment_{step}.json"
            atomic_json(segment, config)
            if current_step < step:
                command = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={len(plan['gpus'])}",
                    "train.py",
                    "--config",
                    str(segment),
                    "--stop-after-step",
                    str(step),
                ]
                env = dict(
                    os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, plan["gpus"]))
                )
                with (stage / "train_console.log").open("a") as log:
                    subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)[
                "state"
            ]
            if (
                state["global_step"] != step
                or read_json(training / "adapter/training_metadata.json")["global_step"]
                != step
            ):
                raise ValueError("training checkpoint and adapter step mismatch")
            temporary = candidate.with_name(candidate.name + ".tmp")
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
            shutil.copy2(checkpoint, temporary / "checkpoint.pt")
            shutil.copytree(training / "adapter", temporary / "adapter")
            temporary.rename(candidate)
        atomic_json(stage / "status.json", {"phase": "validation", "step": step})
        rows.append(validate(stage, plan, source, step, adapter))
        best = best_checkpoint(rows)
        stopping = early_stopping_state(rows)
        atomic_json(
            stage / "selection.json",
            {
                "status": "in_progress",
                "selection_metric": plan["selection_metric"],
                "best": best,
                "evaluated": rows,
                "early_stopping": stopping,
            },
        )
        print(
            f"step={step} macro_f1={rows[-1]['metrics']['macro_f1']:.6f} best_step={best['step']}",
            flush=True,
        )
        if stopping["triggered"]:
            print(
                f"Early stop at checkpoint {step}: 3 checkpoints without improved val Macro F1",
                flush=True,
            )
            break
    best = best_checkpoint(rows)
    stopping = early_stopping_state(rows)
    stop_reason = (
        "early_stopping" if stopping["triggered"] else "training_budget_completed"
    )
    destination = stage / "adapter"
    temporary = stage / "adapter.selected.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(
        best["adapter"],
        temporary,
        ignore=shutil.ignore_patterns(
            "merged_model_vllm", "merged_model_vllm.building"
        ),
    )
    weight_name = "adapter_model.pt"
    if digest(temporary / weight_name) != best["adapter_sha256"]:
        raise ValueError("selected adapter copy hash mismatch")
    selection = {
        "status": "complete",
        "selection_metric": plan["selection_metric"],
        "tie_break": plan["tie_break"],
        "best": best,
        "evaluated": rows,
        "final_adapter": str(destination),
        "test_used_for_selection": False,
        "early_stopping": stopping,
        "stop_reason": stop_reason,
    }
    atomic_json(temporary / "selection.json", selection)
    if destination.exists():
        if digest(destination / weight_name) != best["adapter_sha256"]:
            raise ValueError("existing final adapter differs from selected checkpoint")
        shutil.rmtree(temporary)
    else:
        temporary.rename(destination)
    atomic_json(stage / "selection.json", selection)
    atomic_json(
        stage / "status.json",
        {
            "phase": "complete",
            "best_step": best["step"],
            "macro_f1": best["metrics"]["macro_f1"],
            "final_adapter": str(destination),
            "stop_reason": stop_reason,
            "early_stopping": stopping,
        },
    )
