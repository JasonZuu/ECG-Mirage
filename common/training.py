"""VPT-SFT/DPO training with a frozen backbone, DDP/FSDP, full checkpoints and conditional preferences."""

from __future__ import annotations
import argparse
import copy
import functools
import json
import logging
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from vpt import adapter as vpt_adapter
from vpt import dpo as visual_prompt_dpo
from vpt import method as visual_prompt
from common import (
    ECGCollator,
    ECGDataset,
    ECGPreferenceCollator,
    ECGPreferenceDataset,
    freeze_model,
    load_config,
    load_processor_and_model,
    move_tensors,
    parameter_dtype,
)
from common.metrics import parse_task_answer
from common.sampling import (
    NonEmptyDistributedBatchSampler,
    multiple_choice_nonempty_flags,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
LOGGER = logging.getLogger("ecg_tuning.train")
VPT_METHODS = {"visual_prompt_tuning", "visual_prompt_dpo"}
PREFERENCE_METHODS = {"visual_prompt_dpo"}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stop-after-step",
        type=int,
        default=0,
        help="pause at this update without shortening the LR schedule",
    )
    return parser.parse_args()


def distributed_setup() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("training requires CUDA")
    if world_size > 1:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = local_rank = 0
    torch.cuda.set_device(local_rank)
    return (rank, world_size, local_rank, torch.device("cuda", local_rank))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def reduce_pair(total: float, count: int, device: torch.device) -> tuple[float, int]:
    values = torch.tensor([total, count], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(values)
    return (float(values[0]), int(values[1]))


def average_gradients(parameters: list[torch.nn.Parameter], world_size: int) -> None:
    if world_size <= 1:
        return
    for value in parameters:
        if value.grad is not None:
            dist.all_reduce(value.grad, op=dist.ReduceOp.SUM)
            value.grad.div_(world_size)


def forward_batch(method: str, model, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    return model(batch)


def batch_token_count(batch: dict[str, Any]) -> int:
    if "chosen" in batch and "rejected" in batch:
        return int(batch["chosen"]["attention_mask"].sum()) + int(
            batch["rejected"]["attention_mask"].sum()
        )
    return int(batch["attention_mask"].sum())


@torch.no_grad()
def evaluate(method: str, model, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    count = 0
    for batch in loader:
        batch_size = len(batch["sample_ids"])
        batch = move_tensors(batch, device)
        loss_sum += float(forward_batch(method, model, batch)["loss"]) * batch_size
        count += batch_size
    loss_sum, count = reduce_pair(loss_sum, count, device)
    model.train()
    return {"loss": loss_sum / max(count, 1)}


def save_method_adapter(
    method: str, owner, output: Path, config: dict[str, Any], metadata: dict[str, Any]
) -> None:
    visual_prompt.save_adapter(owner, output, config=config, metadata=metadata)


def checkpoint_signature(
    config, world_size, batches_per_epoch, total_steps, parameters, quota
):
    """Record settings that affect the training trajectory to prevent incompatible resumes."""
    training = config["training"]
    method = config["method"]
    method_key = "visual_prompt_tuning"
    dpo_key = "visual_prompt_dpo"
    return {
        **(
            {"multiple_choice_balance_labels": True}
            if training.get("multiple_choice_balance_labels", False)
            else {}
        ),
        "method": method,
        "model_name_or_path": config["model"]["name_or_path"],
        "attention_implementation": config["model"]["attention_implementation"],
        "world_size": world_size,
        **{
            key: training[key]
            for key in (
                "seed",
                "batch_size",
                "gradient_accumulation_steps",
                "learning_rate",
                "warmup_ratio",
                "weight_decay",
            )
        },
        "learning_rate": float(training["learning_rate"]),
        "multiple_choice_oversample_nonempty": training.get(
            "multiple_choice_oversample_nonempty", False
        ),
        "min_nonempty_per_global_batch": quota,
        "lr_scheduler_type": training.get("lr_scheduler_type", "cosine"),
        "batches_per_epoch": batches_per_epoch,
        "total_steps": total_steps,
        "train_file": str(Path(config["data"]["train_file"]).resolve()),
        "method_config": config[method_key],
        "dpo_config": config[dpo_key] if method in PREFERENCE_METHODS else None,
        "adapter_parameter_shapes": [tuple(p.shape) for p in parameters],
    }


def restore_checkpoint(checkpoint, signature, parameters, optimizer, scheduler):
    """Restore parameters and optimiser state; moved data symlinks must resolve to the same file."""
    saved = dict(checkpoint["signature"])
    saved["train_file"] = str(Path(saved["train_file"]).resolve())
    if checkpoint["format_version"] != 1 or saved != signature:
        differences = [key for key in signature if saved.get(key) != signature[key]]
        raise ValueError(f"checkpoint signature mismatch: {differences}")
    if len(parameters) != len(checkpoint["adapter_parameters"]):
        raise ValueError("checkpoint parameter count mismatch")
    with torch.no_grad():
        for parameter, value in zip(parameters, checkpoint["adapter_parameters"]):
            parameter.copy_(value)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint["state"]


def restore_rng(state, device):
    """Restore this rank's random state after constructing the DataLoader iterator."""
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, signature, parameters, optimizer, scheduler, state, device):
    """Gather random states from all ranks, then atomically save a full checkpoint on rank zero."""
    local_rng = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
    }
    rng_states = [None] * signature["world_size"]
    if dist.is_initialized():
        dist.all_gather_object(rng_states, local_rng)
    else:
        rng_states[0] = local_rng
    if not dist.is_initialized() or dist.get_rank() == 0:
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "format_version": 1,
                "signature": signature,
                "adapter_parameters": [p.detach().cpu() for p in parameters],
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
                "rng_states": rng_states,
            },
            temporary,
        )
        temporary.replace(path)


def main() -> None:
    args = arguments()
    config = load_config(args.config)
    method = str(config["method"])
    rank, world_size, local_rank, device = distributed_setup()
    training = config["training"]
    data_config = config["data"]
    seed = int(training["seed"])
    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    output_dir = Path(training["output_dir"]).expanduser().resolve()
    adapter_dir = output_dir / "adapter"
    checkpoint_path = output_dir / "latest_checkpoint.pt"
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "resolved_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    dataset_class = ECGPreferenceDataset if method in PREFERENCE_METHODS else ECGDataset
    train_set = dataset_class(
        data_config["train_file"],
        data_config.get("image_root"),
        int(data_config["max_train_samples"]),
    )
    eval_set = (
        dataset_class(
            data_config["eval_file"],
            data_config.get("image_root"),
            int(data_config["max_eval_samples"]),
        )
        if data_config.get("eval_file")
        else None
    )
    processor, backbone = load_processor_and_model(config)
    freeze_model(backbone)
    activation_checkpointing = bool(training["activation_checkpointing"])
    if activation_checkpointing:
        backbone.gradient_checkpointing_enable()
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
    marker_text = ""
    marker_placement = "prefix"
    matched_modules: list[str] = []
    initialization: dict[str, Any] = {}
    method_config = config["visual_prompt_tuning"]
    marker_id, marker_text = vpt_adapter.marker_token(
        processor, str(method_config["marker"]), int(method_config["num_tokens"])
    )
    marker_placement = str(method_config["placement"])
    hidden_size = int(backbone.get_input_embeddings().weight.shape[1])
    prompt_adapter = vpt_adapter.ScenePromptAdapter(
        train_set.unique_tasks, hidden_size, int(method_config["num_tokens"])
    )
    prompt_adapter.to(dtype=parameter_dtype(config, "visual_prompt_tuning"))
    vpt_adapter.initialize_adapter(
        backbone, prompt_adapter, marker_id, str(method_config["init"]), seed
    )
    prompt_adapter.metadata.update(
        {
            "model_name_or_path": config["model"]["name_or_path"],
            "placement": marker_placement,
            "marker": method_config["marker"],
            "num_direct_tokens": int(method_config["num_direct_tokens"]),
            "num_visual_tokens": int(method_config["num_visual_tokens"]),
            "routing": "visual_queries_only",
            "training_objective": "conditional_dpo"
            if method == "visual_prompt_dpo"
            else "supervised_finetuning",
        }
    )
    initialization = {
        key: value
        for key, value in prompt_adapter.metadata.items()
        if key.startswith("init_")
    }
    adapter_owner = prompt_adapter
    adapter_params = list(prompt_adapter.parameters())
    if not adapter_params or any((not value.requires_grad for value in adapter_params)):
        raise RuntimeError("adapter construction did not produce trainable parameters")
    trainable_ids = {id(value) for value in adapter_params}
    unexpected = [
        name
        for name, value in backbone.named_parameters()
        if value.requires_grad and id(value) not in trainable_ids
    ]
    if unexpected:
        raise RuntimeError(f"non-adapter parameters are trainable: {unexpected[:5]}")
    dpo_config = config["visual_prompt_dpo"] if method == "visual_prompt_dpo" else None
    reference_initialization = (
        str(dpo_config["reference_initialization"]) if dpo_config else None
    )
    resume_adapter = training.get("resume_adapter")
    if (
        method in PREFERENCE_METHODS
        and reference_initialization == "adapter"
        and (not resume_adapter)
    ):
        resume_adapter = dpo_config["reference_adapter"]
    if resume_adapter:
        loaded = visual_prompt.load_adapter(resume_adapter)
        if (
            loaded.scene_names != adapter_owner.scene_names
            or loaded.hidden_size != adapter_owner.hidden_size
            or loaded.num_tokens != adapter_owner.num_tokens
        ):
            raise ValueError("resume VPT adapter shape or task list does not match")
        adapter_owner.load_state_dict(loaded.state_dict())
        adapter_owner.metadata = loaded.metadata
    reference_adapter = None
    reference_description = None
    if method in PREFERENCE_METHODS:
        if reference_initialization == "fresh":
            if resume_adapter:
                raise ValueError(
                    "training.resume_adapter must be null for fresh DPO initialization"
                )
            reference_adapter = copy.deepcopy(adapter_owner)
            reference_description = "fresh_policy_initialization"
        else:
            reference_adapter = visual_prompt.load_adapter(
                dpo_config["reference_adapter"]
            )
            reference_description = str(dpo_config["reference_adapter"])
    if method == "visual_prompt_dpo":
        if (
            reference_adapter.scene_names != adapter_owner.scene_names
            or reference_adapter.hidden_size != adapter_owner.hidden_size
            or reference_adapter.num_tokens != adapter_owner.num_tokens
        ):
            raise ValueError("DPO reference adapter shape or task list does not match")
        adapter_owner.metadata.update(
            {
                "training_objective": "conditional_dpo",
                "reference_adapter": reference_description,
                "reference_initialization": reference_initialization,
            }
        )
        initialization = {
            key: value
            for key, value in adapter_owner.metadata.items()
            if key.startswith("init_")
        }
    backbone_parameters = sum((value.numel() for value in backbone.parameters()))
    trainable_parameters = sum((value.numel() for value in adapter_params))
    total_parameters = backbone_parameters + trainable_parameters
    strategy = str(training["distributed_strategy"])
    if strategy == "fsdp" and world_size <= 1:
        raise ValueError("FSDP requires torchrun with more than one rank")
    if strategy == "ddp":
        if method == "visual_prompt_tuning":
            model = visual_prompt.VisualPromptModel(
                backbone,
                prompt_adapter,
                marker_id,
                method_config,
                activation_checkpointing=activation_checkpointing,
            )
        elif method == "visual_prompt_dpo":
            model = visual_prompt_dpo.VisualPromptDPOModel(
                backbone,
                prompt_adapter,
                reference_adapter,
                marker_id,
                method_config,
                config["visual_prompt_dpo"],
                activation_checkpointing=activation_checkpointing,
            )
        else:
            model = backbone
        model.to(device)
    else:
        ignored = []
        for module in ignored:
            module.to(device)
        if prompt_adapter is not None:
            prompt_adapter.to(device)
        if reference_adapter is not None:
            reference_adapter.to(device)
        backbone = FSDP(
            backbone,
            auto_wrap_policy=functools.partial(
                size_based_auto_wrap_policy, min_num_params=10000000
            ),
            ignored_modules=ignored,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=device,
            limit_all_gathers=True,
            use_orig_params=True,
        )
        if method == "visual_prompt_tuning":
            model = visual_prompt.VisualPromptModel(
                backbone,
                prompt_adapter,
                marker_id,
                method_config,
                activation_checkpointing=activation_checkpointing,
            )
        elif method == "visual_prompt_dpo":
            model = visual_prompt_dpo.VisualPromptDPOModel(
                backbone,
                prompt_adapter,
                reference_adapter,
                marker_id,
                method_config,
                config["visual_prompt_dpo"],
                activation_checkpointing=activation_checkpointing,
            )
        else:
            model = backbone
    if world_size > 1 and strategy == "ddp":
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )
    set_seed(seed + rank)
    collator_class = (
        ECGPreferenceCollator if method in PREFERENCE_METHODS else ECGCollator
    )
    collator = collator_class(
        processor,
        max_length=int(data_config["max_length"]),
        max_answer_tokens=int(data_config["max_answer_tokens"]),
        marker_text=marker_text,
        marker_placement=marker_placement,
    )
    use_nonempty_batches = bool(
        training["multiple_choice_nonempty_per_batch"]
    ) and train_set.unique_tasks == ["multiple_choice"]
    train_batch_sampler = None
    quota = int(
        training.get(
            "min_nonempty_per_global_batch",
            world_size if training.get("multiple_choice_oversample_nonempty") else 1,
        )
    )
    if use_nonempty_batches:
        train_batch_sampler = NonEmptyDistributedBatchSampler(
            multiple_choice_nonempty_flags(train_set.records),
            batch_size=int(training["batch_size"]),
            rank=rank,
            world_size=world_size,
            seed=seed,
            min_nonempty_per_global_batch=quota,
            label_sets=[
                parse_task_answer(str(record["assistant_text"]), "multiple_choice")
                for record in train_set.records
            ]
            if training.get("multiple_choice_balance_labels", False)
            else None,
        )
        train_sampler = None
    else:
        train_sampler = (
            DistributedSampler(train_set, shuffle=True, seed=seed)
            if world_size > 1
            else None
        )
    eval_sampler = (
        DistributedSampler(eval_set, shuffle=False, drop_last=False)
        if world_size > 1 and eval_set is not None
        else None
    )
    loader_common = {
        "num_workers": int(training["num_workers"]),
        "pin_memory": True,
        "collate_fn": collator,
    }
    train_loader = (
        DataLoader(train_set, batch_sampler=train_batch_sampler, **loader_common)
        if train_batch_sampler is not None
        else DataLoader(
            train_set,
            batch_size=int(training["batch_size"]),
            shuffle=train_sampler is None,
            sampler=train_sampler,
            **loader_common,
        )
    )
    eval_loader = (
        DataLoader(
            eval_set,
            batch_size=int(training["batch_size"]),
            shuffle=False,
            sampler=eval_sampler,
            **loader_common,
        )
        if eval_set is not None
        else None
    )
    train_epoch_sampler = train_batch_sampler or train_sampler
    accumulation = int(training["gradient_accumulation_steps"])
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    requested_steps = math.ceil(float(training["epochs"]) * updates_per_epoch)
    total_steps = int(training["max_steps"]) or requested_steps
    stop_step = args.stop_after_step or total_steps
    if not 0 < stop_step <= total_steps:
        raise ValueError("stop-after-step must be within the full training budget")
    if args.stop_after_step and (train_batch_sampler is None or accumulation != 1):
        raise ValueError(
            "segmented training requires nonempty batch sampling and accumulation=1"
        )
    warmup_steps = round(float(training["warmup_ratio"]) * total_steps)
    optimizer = torch.optim.AdamW(
        adapter_params,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    from transformers import get_scheduler

    scheduler = get_scheduler(
        training.get("lr_scheduler_type", "cosine"),
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    signature = checkpoint_signature(
        config, world_size, len(train_loader), total_steps, adapter_params, quota
    )
    metadata: dict[str, Any] = {
        "method": method,
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_fraction": trainable_parameters / max(total_parameters, 1),
        "matched_modules": matched_modules,
        "world_size": world_size,
        "distributed_strategy": strategy,
        "multiple_choice_balance_labels": bool(
            training.get("multiple_choice_balance_labels", False)
        ),
        "total_steps": total_steps,
        "train_sampling_strategy": "label_balanced_nonempty_global_batch_quota"
        if training.get("multiple_choice_balance_labels", False)
        else (
            "nonempty_global_batch_quota"
            if quota > 1
            else "one_nonempty_per_global_batch"
        )
        if train_batch_sampler is not None
        else "standard",
        "batches_per_epoch": len(train_loader),
        "nonempty_draws_per_epoch": train_batch_sampler.nonempty_draws_per_epoch
        if train_batch_sampler is not None
        else None,
        "min_nonempty_per_global_batch": quota,
        "global_step": 0,
        "reference_adapter": reference_description
        if method in PREFERENCE_METHODS
        else None,
        "reference_initialization": reference_initialization
        if method in PREFERENCE_METHODS
        else None,
        **initialization,
    }
    if rank == 0:
        if matched_modules:
            (output_dir / "matched_modules.json").write_text(
                json.dumps(matched_modules, indent=2), encoding="utf-8"
            )
        LOGGER.info(
            "method=%s, trainable=%d, samples=%d, steps=%d, strategy=%s",
            method,
            trainable_parameters,
            len(train_set),
            total_steps,
            strategy,
        )
        if train_batch_sampler is not None:
            LOGGER.info(
                "multiple-choice sampling=global_nonempty_quota, batches_per_epoch=%d, empty_unique=%d, nonempty_unique=%d, nonempty_draws=%d",
                len(train_batch_sampler),
                len(train_batch_sampler.empty_indices),
                len(train_batch_sampler.nonempty_indices),
                train_batch_sampler.nonempty_draws_per_epoch,
            )
    optimizer.zero_grad(set_to_none=True)
    global_step = micro_step = epoch = batch_in_epoch = 0
    checkpoint_path = output_dir / "latest_checkpoint.pt"
    resume_rng = None
    if training.get("resume_checkpoint"):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = restore_checkpoint(
            checkpoint, signature, adapter_params, optimizer, scheduler
        )
        global_step, micro_step = (state["global_step"], state["micro_step"])
        epoch, batch_in_epoch = (state["epoch"], state["batch_in_epoch"])
        if train_batch_sampler is None or accumulation != 1:
            raise ValueError(
                "complete resume currently requires nonempty batch sampling and accumulation=1"
            )
        resume_rng = checkpoint["rng_states"][rank]
        if rank == 0:
            log_path = output_dir / "train_log.jsonl"
            rows = log_path.read_text().splitlines() if log_path.exists() else []
            rows = [row for row in rows if json.loads(row)["step"] <= global_step]
            log_path.write_text("".join((row + "\n" for row in rows)))
            LOGGER.info(
                "resumed complete checkpoint at step %d/%d, batch=%d, lr=%s",
                global_step,
                total_steps,
                batch_in_epoch,
                scheduler.get_last_lr(),
            )
    progress = tqdm(
        total=total_steps, initial=global_step, disable=rank != 0, desc=method
    )
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    interval_started = time.perf_counter()
    interval_samples = interval_tokens = 0
    try:
        while global_step < stop_step:
            if train_epoch_sampler is not None:
                train_epoch_sampler.set_epoch(epoch)
            if train_batch_sampler is not None:
                train_batch_sampler.start_batch = batch_in_epoch
            loader_iterator = iter(train_loader)
            if resume_rng is not None:
                restore_rng(resume_rng, device)
                resume_rng = None
            for batch_index, batch in enumerate(loader_iterator, start=batch_in_epoch):
                if global_step >= stop_step:
                    break
                interval_samples += len(batch["sample_ids"]) * world_size
                interval_tokens += batch_token_count(batch) * world_size
                batch = move_tensors(batch, device)
                micro_step += 1
                final_micro = batch_index + 1 == len(train_loader)
                synchronize = micro_step % accumulation == 0 or final_micro
                sync_context = (
                    model.no_sync()
                    if isinstance(model, DDP) and (not synchronize)
                    else nullcontext()
                )
                with sync_context:
                    outputs = forward_batch(method, model, batch)
                    (outputs["loss"] / accumulation).backward()
                if not synchronize:
                    continue
                if strategy == "fsdp":
                    average_gradients(adapter_params, world_size)
                if global_step == 0:
                    gradients = [
                        value.grad for value in adapter_params if value.grad is not None
                    ]
                    if not gradients:
                        raise RuntimeError(
                            "adapter received no gradients on the first step"
                        )
                    if any(
                        (not bool(torch.isfinite(grad).all()) for grad in gradients)
                    ):
                        raise RuntimeError(
                            "adapter gradient is non-finite on the first step"
                        )
                    if not any((bool(grad.ne(0).any()) for grad in gradients)):
                        raise RuntimeError(
                            "all adapter gradients are zero on the first step"
                        )
                max_grad_norm = float(training["max_grad_norm"])
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(adapter_params, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                batch_in_epoch = batch_index + 1
                progress.update(1)
                if rank == 0 and global_step % int(training["log_steps"]) == 0:
                    torch.cuda.synchronize(device)
                    seconds = time.perf_counter() - interval_started
                    record = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": float(outputs["loss"].detach()),
                        "learning_rate": scheduler.get_last_lr()[0],
                        "interval_seconds": seconds,
                        "samples_per_second": interval_samples / seconds,
                        "tokens_per_second_approx": interval_tokens / seconds,
                        "peak_memory_allocated_gib": torch.cuda.max_memory_allocated(
                            device
                        )
                        / 2**30,
                        "peak_memory_reserved_gib": torch.cuda.max_memory_reserved(
                            device
                        )
                        / 2**30,
                    }
                    for key, value in outputs.items():
                        if (
                            key != "loss"
                            and torch.is_tensor(value)
                            and (value.numel() == 1)
                        ):
                            record[key] = float(value.detach())
                    append_jsonl(output_dir / "train_log.jsonl", record)
                    progress.set_postfix(loss=f"{record['loss']:.4f}")
                    interval_started = time.perf_counter()
                    interval_samples = interval_tokens = 0
                if global_step % int(training["save_steps"]) == 0:
                    save_checkpoint(
                        checkpoint_path,
                        signature,
                        adapter_params,
                        optimizer,
                        scheduler,
                        dict(
                            global_step=global_step,
                            micro_step=micro_step,
                            epoch=epoch,
                            batch_in_epoch=batch_in_epoch,
                        ),
                        device,
                    )
                if global_step % int(training["save_steps"]) == 0 and rank == 0:
                    metadata["global_step"] = global_step
                    save_method_adapter(
                        method, adapter_owner, adapter_dir, config, metadata
                    )
                    if rank == 0:
                        LOGGER.info(
                            "updated adapter and complete checkpoint at step %d",
                            global_step,
                        )
                eval_steps = int(training["eval_steps"])
                if (
                    eval_loader is not None
                    and eval_steps > 0
                    and (global_step % eval_steps == 0)
                ):
                    metrics = evaluate(method, model, eval_loader, device)
                    if rank == 0:
                        append_jsonl(
                            output_dir / "eval_log.jsonl",
                            {"step": global_step, **metrics},
                        )
                if global_step >= stop_step:
                    break
            if batch_in_epoch == len(train_loader):
                epoch += 1
                batch_in_epoch = 0
        if eval_loader is not None:
            metrics = evaluate(method, model, eval_loader, device)
            if rank == 0:
                append_jsonl(
                    output_dir / "eval_log.jsonl", {"step": global_step, **metrics}
                )
        save_checkpoint(
            checkpoint_path,
            signature,
            adapter_params,
            optimizer,
            scheduler,
            dict(
                global_step=global_step,
                micro_step=micro_step,
                epoch=epoch,
                batch_in_epoch=batch_in_epoch,
            ),
            device,
        )
        if rank == 0:
            metadata["global_step"] = global_step
            save_method_adapter(method, adapter_owner, adapter_dir, config, metadata)
            LOGGER.info(
                "saved %s adapter at step %d/%d to %s",
                method,
                global_step,
                total_steps,
                adapter_dir,
            )
    finally:
        progress.close()
        raw_model = model.module if isinstance(model, DDP) else model
        raw_model.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
