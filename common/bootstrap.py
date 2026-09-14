"""Shared array conversion and metric calculation for case bootstrap estimates."""

from typing import Any

import numpy as np

CONDITIONS = ("correct", "mismatched", "no_image")


def divide(left: float, right: float) -> float:
    """Match the reported metrics by returning zero for a zero denominator."""
    return float(left / right) if right else 0.0


def f1_score(tp: int, fp: int, fn: int) -> float:
    """Calculate single-label F1 from confusion counts."""
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    return divide(2 * precision * recall, precision + recall)


def _label_metrics(tp, fp, fn, tn=None):
    """Convert per-label confusion counts to metrics, preserving floating-point operation order."""
    precision, recall = divide(tp, tp + fp), divide(tp, tp + fn)
    result = {
        "support": tp + fn,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(tp, fp, fn),
    }
    if tn is not None:
        result["specificity"] = divide(tn, tn + fp)
        result["balanced_accuracy"] = (recall + result["specificity"]) / 2
    return result


def binary_metrics(reference, prediction, indices):
    """Use the same binary metrics for bootstrap estimates and full-data reports."""
    truth, guess = reference[indices], prediction[indices]
    details = {}
    total_tp = total_fp = total_fn = 0
    for code, label in enumerate("AB"):
        tp = int(np.sum((truth == code) & (guess == code)))
        fp = int(np.sum((truth != code) & (guess == code)))
        fn = int(np.sum((truth == code) & (guess != code)))
        details[label] = _label_metrics(tp, fp, fn)
        total_tp, total_fp, total_fn = total_tp + tp, total_fp + fp, total_fn + fn
    return {
        "balanced_accuracy": sum(v["recall"] for v in details.values()) / 2,
        "macro_f1": sum(v["f1"] for v in details.values()) / 2,
        "micro_f1": f1_score(total_tp, total_fp, total_fn),
        "sensitivity_A": details["A"]["recall"],
        "specificity_B": details["B"]["recall"],
        "per_label": details,
    }


def multiple_choice_metrics(reference, prediction, valid, indices):
    """Calculate multilabel, empty-answer and Jaccard metrics over the fixed labels A–F."""
    truth, guess, is_valid = reference[indices], prediction[indices], valid[indices]
    details = {}
    total_tp = total_fp = total_fn = 0
    for code, label in enumerate("ABCDEF"):
        left, right = truth[:, code], guess[:, code]
        tp, fp = int(np.sum(left & right)), int(np.sum(~left & right))
        fn, tn = int(np.sum(left & ~right)), int(np.sum(~left & ~right))
        details[label] = _label_metrics(tp, fp, fn, tn)
        total_tp, total_fp, total_fn = total_tp + tp, total_fp + fp, total_fn + fn
    empty = ~np.any(truth, axis=1)
    exact = is_valid & np.all(guess == truth, axis=1)
    intersections = np.sum(truth & guess, axis=1)
    unions = np.sum(truth | guess, axis=1)
    # Preserve the original accumulation order to match historical aggregate values.
    jaccard = [
        float(i / u) if ok and u else 1.0 if ok else 0.0
        for i, u, ok in zip(intersections, unions, is_valid)
    ]
    return {
        "balanced_accuracy": sum(v["balanced_accuracy"] for v in details.values()) / 6,
        "macro_f1": sum(v["f1"] for v in details.values()) / 6,
        "micro_f1": f1_score(total_tp, total_fp, total_fn),
        "mean_jaccard": sum(jaccard) / len(jaccard),
        "empty_prediction_rate": float(np.sum(is_valid & ~np.any(guess, axis=1)))
        / len(guess),
        "empty_accuracy": divide(int(np.sum(exact & empty)), int(np.sum(empty))),
        "per_label": details,
    }


def arrays_for_run(run: dict[str, Any]) -> dict[str, Any]:
    """Convert parsed answers to arrays suitable for repeated resampling."""
    task = str(run["summary"]["task"])
    records = run["records"]
    if task == "binary_classification":
        label_code = {"A": 0, "B": 1}
        reference = np.asarray(
            [label_code[value] for value in run["references"]], dtype=np.int8
        )
        predictions = {
            condition: np.asarray(
                [
                    label_code.get(item.get("prediction_answer"), -1)
                    for item in records[condition]
                ],
                dtype=np.int8,
            )
            for condition in records
        }
        return {"reference": reference, "predictions": predictions}

    reference = np.zeros((len(run["ids"]), 6), dtype=bool)
    for row, answer in enumerate(run["references"]):
        for label in answer:
            reference[row, ord(label) - ord("A")] = True
    predictions: dict[str, np.ndarray] = {}
    valid: dict[str, np.ndarray] = {}
    for condition in records:
        predictions[condition] = np.zeros_like(reference)
        valid[condition] = np.asarray(
            [bool(item["prediction_json_valid"]) for item in records[condition]],
            dtype=bool,
        )
        for row, item in enumerate(records[condition]):
            for label in item.get("prediction_answer") or ():
                predictions[condition][row, ord(label) - ord("A")] = True
    return {
        "reference": reference,
        "predictions": predictions,
        "valid": valid,
    }


