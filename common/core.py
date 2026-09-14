"""VPT configuration, data loading and assistant-only loss utilities."""

from __future__ import annotations
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = -100
DEFAULTS: dict[str, Any] = {
    "model": {
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "local_files_only": True,
        "attention_implementation": "sdpa",
        "device_map": None,
    },
    "visual_prompt_tuning": {
        "num_tokens": 4,
        "num_direct_tokens": 0,
        "num_visual_tokens": 4,
        "marker": "<|fim_pad|>",
        "placement": "user_before_image",
        "init": "half_mean_norm_normal",
        "dropout": 0.0,
        "orthogonality_weight": 0.0,
        "parameter_dtype": "float32",
    },
    "visual_prompt_dpo": {
        "beta": 0.1,
        "label_smoothing": 0.0,
        "sft_weight": 0.1,
        "reference_adapter": None,
        "reference_initialization": "adapter",
    },
    "data": {
        "image_root": None,
        "eval_file": None,
        "max_train_samples": 0,
        "max_eval_samples": 0,
        "max_length": 65536,
        "max_answer_tokens": 128,
    },
    "training": {
        "output_dir": "outputs/vpt/training",
        "epochs": 1.0,
        "max_steps": 0,
        "batch_size": 8,
        "multiple_choice_nonempty_per_batch": True,
        "multiple_choice_oversample_nonempty": False,
        "gradient_accumulation_steps": 1,
        "learning_rate": 0.0002,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "seed": 20260813,
        "num_workers": 0,
        "log_steps": 10,
        "eval_steps": 0,
        "save_steps": 100,
        "activation_checkpointing": True,
        "distributed_strategy": "ddp",
        "resume_adapter": None,
        "resume_checkpoint": True,
    },
    "generation": {
        "max_new_tokens": 128,
        "do_sample": False,
        "temperature": None,
        "checkpoint_every": 50,
    },
}


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"configuration must be a YAML mapping: {config_path}")
    config = _merge(DEFAULTS, raw)
    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    if config.get("method") not in ("visual_prompt_tuning", "visual_prompt_dpo"):
        raise ValueError(
            "only visual_prompt_tuning and visual_prompt_dpo are supported"
        )
    method = config.get("method")
    for section in (
        "model",
        "visual_prompt_tuning",
        "visual_prompt_dpo",
        "data",
        "training",
        "generation",
    ):
        if not isinstance(config.get(section), dict):
            raise TypeError(f"config section {section!r} must be a mapping")
    if not config["model"].get("name_or_path"):
        raise ValueError("model.name_or_path is required")
    prompt = config["visual_prompt_tuning"]
    total = int(prompt["num_tokens"])
    direct = int(prompt["num_direct_tokens"])
    visual = int(prompt["num_visual_tokens"])
    if total <= 0 or direct < 0 or visual <= 0 or (direct + visual != total):
        raise ValueError(
            "visual prompt counts require num_tokens > 0, num_direct_tokens >= 0, num_visual_tokens > 0, and direct + visual = total"
        )
    if prompt["placement"] not in {"prefix", "user_before_image"}:
        raise ValueError("visual_prompt_tuning.placement is invalid")
    if not 0.0 <= float(prompt["dropout"]) < 1.0:
        raise ValueError("visual_prompt_tuning.dropout must be in [0, 1)")
    if method == "visual_prompt_dpo":
        dpo = config["visual_prompt_dpo"]
        if float(dpo["beta"]) <= 0:
            raise ValueError("visual_prompt_dpo.beta must be positive")
        if not 0.0 <= float(dpo["label_smoothing"]) < 0.5:
            raise ValueError("visual_prompt_dpo.label_smoothing must be in [0, 0.5)")
        if float(dpo["sft_weight"]) < 0:
            raise ValueError("visual_prompt_dpo.sft_weight must be non-negative")
        reference_initialization = str(dpo["reference_initialization"])
        if reference_initialization not in {"adapter", "fresh"}:
            raise ValueError(
                "visual_prompt_dpo.reference_initialization must be 'adapter' or 'fresh'"
            )
        if reference_initialization == "adapter" and (not dpo.get("reference_adapter")):
            raise ValueError(
                "visual_prompt_dpo.reference_adapter is required when reference_initialization='adapter'"
            )
        if reference_initialization == "fresh" and dpo.get("reference_adapter"):
            raise ValueError(
                "visual_prompt_dpo.reference_adapter must be null when reference_initialization='fresh'"
            )
        if float(prompt["dropout"]) != 0:
            raise ValueError(
                "visual_prompt_tuning.dropout must be 0 for paired DPO routing"
            )
    for section in ("visual_prompt_tuning",):
        if config[section]["parameter_dtype"] not in {"float32", "model"}:
            raise ValueError(f"{section}.parameter_dtype must be 'float32' or 'model'")
    data = config["data"]
    if not data.get("train_file"):
        raise ValueError("data.train_file is required")
    if int(data["max_length"]) <= 0 or int(data["max_answer_tokens"]) <= 0:
        raise ValueError("data length limits must be positive")
    training = config["training"]
    if int(training["batch_size"]) <= 0:
        raise ValueError("training.batch_size must be positive")
    if not isinstance(training["multiple_choice_nonempty_per_batch"], bool):
        raise TypeError("training.multiple_choice_nonempty_per_batch must be boolean")
    if not isinstance(training["multiple_choice_oversample_nonempty"], bool):
        raise TypeError("training.multiple_choice_oversample_nonempty must be boolean")
    if training["multiple_choice_oversample_nonempty"] and (
        not training["multiple_choice_nonempty_per_batch"]
    ):
        raise ValueError(
            "training.multiple_choice_oversample_nonempty requires multiple_choice_nonempty_per_batch=true"
        )
    if int(training["gradient_accumulation_steps"]) <= 0:
        raise ValueError("training.gradient_accumulation_steps must be positive")
    scheduler_type = str(training["lr_scheduler_type"])
    if scheduler_type not in {"constant", "cosine"}:
        raise ValueError("training.lr_scheduler_type must be constant or cosine")
    warmup_ratio = float(training["warmup_ratio"])
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("training.warmup_ratio must be in [0, 1)")
    if scheduler_type == "constant" and warmup_ratio != 0.0:
        raise ValueError("training.warmup_ratio must be 0 for a constant scheduler")
    if int(training["save_steps"]) <= 0:
        raise ValueError("training.save_steps must be positive")
    if not isinstance(training["resume_checkpoint"], bool):
        raise TypeError("training.resume_checkpoint must be boolean")
    if training["distributed_strategy"] not in {"ddp", "fsdp"}:
        raise ValueError("training.distributed_strategy must be 'ddp' or 'fsdp'")


def torch_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(
            f"unsupported dtype {name!r}; choose from {sorted(mapping)}"
        ) from exc


def parameter_dtype(config: dict[str, Any], section: str) -> torch.dtype:
    requested = config[section]["parameter_dtype"]
    return (
        torch_dtype(config["model"]["dtype"]) if requested == "model" else torch.float32
    )


def load_processor_and_model(config: dict[str, Any], *, inference: bool = False):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_config = config["model"]
    common = {
        "trust_remote_code": bool(model_config["trust_remote_code"]),
        "local_files_only": bool(model_config["local_files_only"]),
    }
    processor = AutoProcessor.from_pretrained(model_config["name_or_path"], **common)
    processor.tokenizer.padding_side = "left"
    kwargs: dict[str, Any] = {
        **common,
        "dtype": torch_dtype(model_config["dtype"]),
        "low_cpu_mem_usage": True,
        "attn_implementation": model_config["attention_implementation"],
    }
    if inference and model_config.get("device_map"):
        kwargs["device_map"] = model_config["device_map"]
    model = AutoModelForImageTextToText.from_pretrained(
        model_config["name_or_path"], **kwargs
    )
    return (processor, model)


def freeze_model(model: torch.nn.Module) -> None:
    for value in model.parameters():
        value.requires_grad_(False)


def move_tensors(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:

    def move(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.to(device, non_blocking=True)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        return value

    return {key: move(value) for key, value in batch.items()}


def target_suffix_logits_to_keep(
    labels: torch.Tensor, ignore_index: int = IGNORE_INDEX
) -> int:
    """Return the target suffix plus its preceding causal-logit position."""
    supervised = labels.ne(ignore_index)
    counts = supervised.sum(dim=-1)
    if not bool(counts.gt(0).all()):
        raise ValueError("every sample must contain supervised assistant tokens")
    for row, count in zip(supervised, counts):
        count_value = int(count.item())
        if not bool(row[-count_value:].all()) or bool(row[:-count_value].any()):
            raise ValueError("supervised labels must form a contiguous suffix")
    return min(labels.shape[-1], int(counts.max().item()) + 1)


def target_suffix_causal_lm_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = IGNORE_INDEX
) -> torch.Tensor:
    kept = logits.shape[-2]
    shifted_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    shifted_labels = shifted_labels[..., -kept:].contiguous()
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1).to(logits.device),
        ignore_index=ignore_index,
    )


def target_suffix_sequence_logps(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed answer-token log probabilities and token counts per row."""
    kept = logits.shape[-2]
    shifted_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    shifted_labels = shifted_labels[..., -kept:].to(logits.device).contiguous()
    valid = shifted_labels.ne(ignore_index)
    counts = valid.sum(dim=-1)
    if not bool(counts.gt(0).all()):
        raise ValueError("every sample must contain supervised assistant tokens")
    safe_labels = shifted_labels.masked_fill(~valid, 0)
    token_logps = (
        logits.float()
        .log_softmax(dim=-1)
        .gather(-1, safe_labels.unsqueeze(-1))
        .squeeze(-1)
    )
    return ((token_logps * valid).sum(dim=-1), counts)


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(
        (isinstance(item, dict) for item in records)
    ):
        raise TypeError(f"dataset must be a JSON list or JSONL objects: {path}")
    return records


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content", message.get("value", ""))
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            (
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        )
    return str(content)


def _resolve_media_path(value: Any, image_root: Path) -> Path:
    raw = Path(str(value)).expanduser()
    candidate = raw if raw.is_absolute() else image_root / raw
    parts = candidate.parts
    if "ehr_datasets" in parts:
        marker = parts.index("ehr_datasets")
        return Path(__file__).absolute().parents[1] / "data" / Path(*parts[marker:])
    return candidate.resolve()


class ECGDataset(Dataset):
    """Portable multimodal records with optional images and a chat target."""

    def __init__(
        self,
        data_file: str | Path,
        image_root: str | Path | None = None,
        max_samples: int = 0,
    ) -> None:
        self.data_file = Path(data_file).expanduser().resolve()
        self.image_root = (
            Path(image_root).expanduser().resolve()
            if image_root
            else self.data_file.parent
        )
        self.records: list[dict[str, Any]] = []
        for index, record in enumerate(_read_records(self.data_file)):
            images = record.get("images", [])
            messages = record.get("messages")
            if not isinstance(images, list) or not isinstance(messages, list):
                raise ValueError(
                    f"record {index} needs list-valued images and messages"
                )
            system_text = user_text = assistant_text = ""
            for message in messages:
                role = message.get("role", message.get("from"))
                if role == "system" and (not system_text):
                    system_text = _message_text(message).strip()
                elif role in {"user", "human"} and (not user_text):
                    user_text = _message_text(message).strip()
                elif role in {"assistant", "gpt"} and (not assistant_text):
                    assistant_text = _message_text(message).strip()
            if not user_text or not assistant_text:
                raise ValueError(
                    f"record {index} needs non-empty user and assistant messages"
                )
            resolved: list[Path] = []
            for image in images:
                path = _resolve_media_path(image, self.image_root)
                resolved.append(path)
            self.records.append(
                {
                    "id": str(record.get("id", index)),
                    "task": str(record.get("task", record.get("scene", ""))),
                    "condition": str(record.get("condition", "correct")),
                    "image_paths": resolved,
                    "system_text": system_text,
                    "user_text": user_text,
                    "assistant_text": assistant_text,
                }
            )
            if max_samples > 0 and len(self.records) >= max_samples:
                break
        if not self.records:
            raise ValueError(f"dataset is empty: {self.data_file}")
        self.unique_tasks = sorted({item["task"] for item in self.records})

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.records[index])
        frames: list[Image.Image] = []
        for path in item.pop("image_paths"):
            with Image.open(path) as image:
                frames.append(image.convert("RGB").copy())
        item["images"] = frames
        return item


class ECGPreferenceDataset(Dataset):
    """Paired records whose only conditioning difference is the ECG image."""

    def __init__(
        self,
        data_file: str | Path,
        image_root: str | Path | None = None,
        max_samples: int = 0,
    ) -> None:
        self.data_file = Path(data_file).expanduser().resolve()
        self.image_root = (
            Path(image_root).expanduser().resolve()
            if image_root
            else self.data_file.parent
        )
        self.records: list[dict[str, Any]] = []
        for index, record in enumerate(_read_records(self.data_file)):
            chosen_images = record.get("chosen_images")
            rejected_images = record.get("rejected_images")
            messages = record.get("messages")
            if (
                not isinstance(chosen_images, list)
                or not isinstance(rejected_images, list)
                or (not isinstance(messages, list))
            ):
                raise ValueError(
                    f"record {index} needs chosen_images, rejected_images, and messages"
                )
            if not chosen_images or len(chosen_images) != len(rejected_images):
                raise ValueError(
                    f"record {index} needs equal non-empty chosen/rejected image lists"
                )
            system_text = user_text = assistant_text = ""
            for message in messages:
                role = message.get("role", message.get("from"))
                if role == "system" and (not system_text):
                    system_text = _message_text(message).strip()
                elif role in {"user", "human"} and (not user_text):
                    user_text = _message_text(message).strip()
                elif role in {"assistant", "gpt"} and (not assistant_text):
                    assistant_text = _message_text(message).strip()
            if not user_text or not assistant_text:
                raise ValueError(
                    f"record {index} needs non-empty user and assistant messages"
                )

            def resolve_many(values: list[Any]) -> list[Path]:
                resolved = []
                for value in values:
                    path = _resolve_media_path(value, self.image_root)
                    resolved.append(path)
                return resolved

            chosen_paths = resolve_many(chosen_images)
            rejected_paths = resolve_many(rejected_images)
            if chosen_paths == rejected_paths:
                raise ValueError(f"record {index} chosen and rejected images are equal")
            self.records.append(
                {
                    "id": str(record.get("id", index)),
                    "task": str(record.get("task", record.get("scene", ""))),
                    "chosen_paths": chosen_paths,
                    "rejected_paths": rejected_paths,
                    "system_text": system_text,
                    "user_text": user_text,
                    "assistant_text": assistant_text,
                }
            )
            if max_samples > 0 and len(self.records) >= max_samples:
                break
        if not self.records:
            raise ValueError(f"preference dataset is empty: {self.data_file}")
        self.unique_tasks = sorted({item["task"] for item in self.records})

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _load_images(paths: list[Path]) -> list[Image.Image]:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        return images

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        common = {
            "id": record["id"],
            "task": record["task"],
            "system_text": record["system_text"],
            "user_text": record["user_text"],
            "assistant_text": record["assistant_text"],
        }
        return {
            "id": record["id"],
            "task": record["task"],
            "chosen": {
                **common,
                "condition": "correct",
                "images": self._load_images(record["chosen_paths"]),
            },
            "rejected": {
                **common,
                "condition": "mismatched",
                "images": self._load_images(record["rejected_paths"]),
            },
        }


def conversation(
    item: dict[str, Any], include_answer: bool, marker_text: str = ""
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if item.get("system_text"):
        messages.append({"role": "system", "content": item["system_text"]})
    content: list[dict[str, Any]] = []
    if marker_text:
        content.append({"type": "text", "text": marker_text})
    content.extend(
        ({"type": "image", "image": image} for image in item.get("images", []))
    )
    content.append({"type": "text", "text": item["user_text"]})
    messages.append({"role": "user", "content": content})
    if include_answer:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": item["assistant_text"]}],
            }
        )
    return messages


def apply_chat_template(processor, messages, *, generation_prompt: bool) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": generation_prompt,
        "enable_thinking": False,
    }
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        return processor.apply_chat_template(messages, **kwargs)


def close_images(items: Iterable[dict[str, Any]]) -> None:
    for item in items:
        for image in item.get("images", []):
            image.close()


def processor_call(processor, texts: list[str], images, max_length: int):
    kwargs = {
        "text": texts,
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
        "max_length": max_length,
    }
    has_images = [bool(group) for group in images]
    if any(has_images) and (not all(has_images)):
        raise ValueError("a batch cannot mix image and no-image records")
    if all(has_images):
        kwargs["images"] = images
    return processor(**kwargs)


class ECGCollator:
    """Render chats and supervise only the contiguous assistant suffix."""

    def __init__(
        self,
        processor,
        max_length: int,
        max_answer_tokens: int,
        marker_text: str = "",
        marker_placement: str = "prefix",
    ) -> None:
        self.processor = processor
        self.max_length = int(max_length)
        self.max_answer_tokens = int(max_answer_tokens)
        self.marker_text = marker_text
        if marker_placement not in {"prefix", "user_before_image"}:
            raise ValueError("marker_placement must be 'prefix' or 'user_before_image'")
        self.marker_placement = marker_placement

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        tokenizer = self.processor.tokenizer
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        for item in batch:
            answer_ids = tokenizer(
                item["assistant_text"], add_special_tokens=False
            ).input_ids[: self.max_answer_tokens]
            truncated = dict(item)
            truncated["assistant_text"] = tokenizer.decode(
                answer_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            outer_marker = self.marker_text if self.marker_placement == "prefix" else ""
            user_marker = (
                self.marker_text if self.marker_placement == "user_before_image" else ""
            )
            full_texts.append(
                outer_marker
                + apply_chat_template(
                    self.processor,
                    conversation(truncated, True, user_marker),
                    generation_prompt=False,
                )
            )
            prompt_texts.append(
                outer_marker
                + apply_chat_template(
                    self.processor,
                    conversation(item, False, user_marker),
                    generation_prompt=True,
                )
            )
        images = [item["images"] for item in batch]
        try:
            inputs = processor_call(self.processor, full_texts, images, self.max_length)
            prompts = processor_call(
                self.processor, prompt_texts, images, self.max_length
            )
        finally:
            close_images(batch)
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = IGNORE_INDEX
        for row in range(labels.shape[0]):
            full_valid = inputs["attention_mask"][row].bool()
            prompt_valid = prompts["attention_mask"][row].bool()
            full_ids = inputs["input_ids"][row, full_valid]
            prompt_ids = prompts["input_ids"][row, prompt_valid]
            compare = min(full_ids.numel(), prompt_ids.numel())
            difference = torch.nonzero(
                full_ids[:compare] != prompt_ids[:compare], as_tuple=False
            ).flatten()
            assistant_start = int(difference[0]) if difference.numel() else compare
            valid_positions = torch.nonzero(full_valid, as_tuple=False).flatten()
            labels[row, valid_positions[:assistant_start]] = IGNORE_INDEX
            if not bool(labels[row].ne(IGNORE_INDEX).any()):
                raise ValueError(
                    "sample has no supervised assistant tokens after truncation; increase data.max_length or shorten the input"
                )
        return {
            **dict(inputs),
            "labels": labels,
            "sample_ids": [item["id"] for item in batch],
            "task_names": [item["task"] for item in batch],
        }


class ECGPreferenceCollator:
    """Collate correct/mismatched ECG contexts without mixing their images."""

    def __init__(
        self,
        processor,
        max_length: int,
        max_answer_tokens: int,
        marker_text: str = "",
        marker_placement: str = "prefix",
    ) -> None:
        self.base = ECGCollator(
            processor, max_length, max_answer_tokens, marker_text, marker_placement
        )

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        chosen_items = [item["chosen"] for item in batch]
        rejected_items = [item["rejected"] for item in batch]
        try:
            chosen = self.base(chosen_items)
        except BaseException:
            close_images(rejected_items)
            raise
        rejected = self.base(rejected_items)
        sample_ids = [item["id"] for item in batch]
        task_names = [item["task"] for item in batch]
        if chosen["sample_ids"] != sample_ids or rejected["sample_ids"] != sample_ids:
            raise RuntimeError("preference pair order changed during collation")
        return {
            "chosen": chosen,
            "rejected": rejected,
            "sample_ids": sample_ids,
            "task_names": task_names,
        }


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)
