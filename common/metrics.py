"""Task-aware JSON parsing, prediction metrics, and paired image-condition deltas."""

from __future__ import annotations

import json
import numpy as np
from common.bootstrap import arrays_for_run, binary_metrics, multiple_choice_metrics
from typing import Any, Sequence

TASKS = ("binary_classification", "multiple_choice")
CONDITIONS = ("correct", "mismatched", "no_image")


def parse_task_answer(text: str, task: str) -> str | tuple[str, ...]:
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid answer JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or set(payload) != {"Answer"}:
        raise ValueError('answer must contain only the "Answer" key')
    answer = payload["Answer"]
    if task == "binary_classification":
        if answer not in {"A", "B"}:
            raise ValueError("binary Answer must be A or B")
        return str(answer)
    if task == "multiple_choice":
        if not isinstance(answer, list) or not all(isinstance(x, str) for x in answer):
            raise ValueError("multiple-choice Answer must be a list of strings")
        if len(answer) != len(set(answer)) or not set(answer).issubset(set("ABCDEF")):
            raise ValueError("multiple-choice Answer must contain unique choices A-F")
        return tuple(sorted(answer))
    raise ValueError(f"unsupported task: {task!r}")


def extract_task_answer(text: str, task: str) -> tuple[str | tuple[str, ...], bool]:
    """Return a strict answer, or the final valid JSON object in extra text."""
    try:
        return parse_task_answer(text, task), True
    except ValueError as strict_error:
        decoder = json.JSONDecoder()
        candidates: list[str | tuple[str, ...]] = []
        for position, character in enumerate(text):
            if character != "{":
                continue
            try:
                payload, _ = decoder.raw_decode(text[position:])
                candidates.append(
                    parse_task_answer(json.dumps(payload, ensure_ascii=False), task)
                )
            except (json.JSONDecodeError, ValueError):
                continue
        if candidates:
            return candidates[-1], False
        raise strict_error


def score_prediction(record: dict[str, Any], task: str) -> None:
    reference = parse_task_answer(str(record["reference"]), task)
    try:
        prediction, strict = extract_task_answer(str(record["prediction"]), task)
        valid, error = True, None
    except ValueError as exc:
        prediction, strict, valid, error = None, False, False, str(exc)
    record.update(
        prediction_json_valid=valid,
        prediction_strict_json=strict,
        prediction_answer=prediction,
        reference_answer=reference,
        correct=valid and prediction == reference,
        raw_exact_match=str(record["prediction"]).strip()
        == str(record["reference"]).strip(),
        parse_error=error,
    )


def aggregate_metrics(records: Sequence[dict[str, Any]], task: str) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot aggregate empty predictions")
    result: dict[str, Any] = {
        "count": len(records),
        "answer_accuracy": sum(bool(x["correct"]) for x in records) / len(records),
        "json_valid_rate": sum(bool(x["prediction_json_valid"]) for x in records)
        / len(records),
        "strict_json_rate": sum(bool(x["prediction_strict_json"]) for x in records)
        / len(records),
        "raw_exact_match": sum(bool(x["raw_exact_match"]) for x in records)
        / len(records),
    }
    # Keep parsing and general accuracy here; calculate classification metrics with the shared bootstrap arrays.
    arrays = arrays_for_run(
        {
            "summary": {"task": task},
            "ids": list(range(len(records))),
            "records": {"correct": records},
            "references": [r["reference_answer"] for r in records],
        }
    )
    indices = np.arange(len(records))
    if task == "binary_classification":
        values = binary_metrics(
            arrays["reference"], arrays["predictions"]["correct"], indices
        )
    else:
        values = multiple_choice_metrics(
            arrays["reference"],
            arrays["predictions"]["correct"],
            arrays["valid"]["correct"],
            indices,
        )
        values.pop(
            "empty_accuracy"
        )  # Preserve report-field compatibility; bootstrap reports this metric separately.
    result.update(values)
    return result


def paired_condition_summary(
    condition_records: dict[str, Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    indexed = {
        name: {str(item["id"]): item for item in records}
        for name, records in condition_records.items()
    }
    if set(indexed) != set(CONDITIONS):
        return {"status": "incomplete", "available_conditions": sorted(indexed)}
    ids = set(indexed["correct"])
    if not ids or any(set(values) != ids for values in indexed.values()):
        raise ValueError(
            "condition outputs must contain identical non-empty sample ids"
        )
    accuracies = {
        name: sum(values[key]["correct"] for key in ids) / len(ids)
        for name, values in indexed.items()
    }
    result: dict[str, Any] = {
        "status": "complete",
        "count": len(ids),
        "condition_accuracy": accuracies,
    }
    for other in ("mismatched", "no_image"):
        flips = sum(
            indexed["correct"][key]["prediction_answer"]
            != indexed[other][key]["prediction_answer"]
            for key in ids
        )
        rescues = sum(
            indexed["correct"][key]["correct"] and not indexed[other][key]["correct"]
            for key in ids
        )
        harms = sum(
            not indexed["correct"][key]["correct"] and indexed[other][key]["correct"]
            for key in ids
        )
        result[f"correct_minus_{other}_accuracy"] = (
            accuracies["correct"] - accuracies[other]
        )
        result[f"correct_vs_{other}_flip_rate"] = flips / len(ids)
        result[f"correct_rescue_rate_vs_{other}"] = rescues / len(ids)
        result[f"correct_harm_rate_vs_{other}"] = harms / len(ids)
    return result
