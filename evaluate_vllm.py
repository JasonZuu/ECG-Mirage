#!/usr/bin/env python
"""Evaluate any trained ECG tuning adapter with vLLM."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from common.vllm_evaluation import evaluate_vllm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--task",
        required=True,
        choices=("binary_classification", "multiple_choice"),
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=65_536)
    parser.add_argument("--max-tokens", type=int, default=2_048)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="vLLM scheduler token budget; 0 uses the vLLM default",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=0,
        help="vLLM scheduler sequence limit; 0 uses the vLLM default",
    )
    parser.add_argument(
        "--request-batch-size",
        type=int,
        # Submit all pending requests by default and let vLLM schedule them.
        default=0,
        help="outer submission batch size; default 0 submits all requests to vLLM",
    )
    parser.add_argument(
        "--condition",
        action="append",
        choices=("correct", "mismatched", "no_image"),
        help="evaluate only this condition; repeat to select multiple",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--enforce-eager", action="store_true", help="disable CUDA graph capture"
    )
    parser.add_argument(
        "--include-original",
        action="store_true",
        help="also evaluate the base model (supported by VPT)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    summary = evaluate_vllm(
        config_path=args.config,
        adapter_path=args.adapter,
        evaluation_dir=args.evaluation_dir,
        output_dir=args.output_dir,
        task=args.task,
        split=args.split,
        max_samples=args.max_samples,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        request_batch_size=args.request_batch_size,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        resume=args.resume,
        enforce_eager=args.enforce_eager,
        include_original=args.include_original,
        conditions=tuple(args.condition) if args.condition else None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
