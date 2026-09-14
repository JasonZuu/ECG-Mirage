#!/usr/bin/env bash
# Run from the standalone repository in an activated Conda environment; use one GPU by default.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python train.py --config examples/vpt-sft.yaml
python train.py --config examples/vpt-dpo.yaml
python evaluate_vllm.py --config examples/vpt-dpo.yaml \
  --adapter outputs/smoke/vpt-dpo/adapter \
  --evaluation-dir examples/multiple_choice --output-dir outputs/smoke/inference \
  --task multiple_choice --split test --max-model-len 4096 --max-tokens 128 \
  --gpu-memory-utilization 0.6
