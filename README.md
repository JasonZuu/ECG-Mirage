# ECG Mirage: Visual Prompt Tuning with Conditional DPO

ECG Mirage describes clinical predictions that do not meaningfully benefit from the correct patient's ECG. This repository implements **VPT-SFT + DPO**: four visual prompt tokens are trained with matched-ECG supervision, then conditional preference optimisation, while the Qwen3.5-4B backbone remains frozen. DPO compares the same reference answer under matched and mismatched ECGs, keeping the EHR and question fixed.

The code supports **ICU admission** and **clinical deterioration** , with training, checkpoint selection and vLLM evaluation. It also includes base-model inference and the deterioration DPO-without-SFT ablation. Model weights and full clinical datasets are not included.

## Quick Start

Run commands from this directory in a compatible **Python 3.12 Conda environment** with the dependencies in `requirements.txt`. Training and inference require an NVIDIA GPU with compatible CUDA support. Place the model, tokenizer and processor in `models/Qwen3.5-4B/`, or update `model.name_or_path` in the configurations.

**Try the example pipeline.** Run inside tmux to keep long jobs alive:

```bash
tmux new -s vpt
CUDA_VISIBLE_DEVICES=0 bash scripts/smoke_run.sh
```

This runs two SFT steps, two DPO steps and evaluation under `correct`, `mismatched` and `no_image`, writing to `outputs/smoke/`. The masked text examples and synthetic images are for checking the pipeline, not measuring clinical performance. The examples use empty image lists for `no_image`.

**Prepare your data.** Follow the JSONL examples in `examples/<task>/`. SFT records contain `id`, `task`, `messages` and `images`; DPO uses `chosen_images` and `rejected_images` with the same messages and reference answer. Image paths are relative to the JSONL file. Keep splits patient-disjoint and evaluation IDs aligned across all three conditions.

The configurations expect:

```text
data/<task>/train_sft.jsonl
data/<task>/train_dpo.jsonl
data/<task>/validation/<task>_validation_correct.jsonl
data/<task>/test/<task>_test_correct.jsonl
data/<task>/test/<task>_test_mismatched.jsonl
data/<task>/test/<task>_test_no_image.jsonl
```

**Train SFT, then DPO.** Update the YAML paths and run in the same tmux session:

```bash
TASK=multiple_choice  # Use binary_classification for ICU admission.

python train_select.py --config "configs/$TASK/vpt-sft.yaml" \
  --task "$TASK" --gpus 0,1,2,3 \
  --validation-dir "data/$TASK/validation"

python train_select.py --config "configs/$TASK/vpt-dpo.yaml" \
  --task "$TASK" --gpus 0,1,2,3 \
  --validation-dir "data/$TASK/validation"
```

Selection uses correct-image validation Macro F1. Selected adapters are saved to `outputs/<task>/<method>/adapter/`; DPO initialises both policy and reference from the selected SFT adapter. The configurations assume four GPUs; adjust batch settings if changing that count.

**Evaluate the selected adapter:**

```bash
CUDA_VISIBLE_DEVICES=0,1 python evaluate_vllm.py \
  --config "configs/$TASK/vpt-dpo.yaml" \
  --adapter "outputs/$TASK/vpt-dpo/adapter" \
  --evaluation-dir "data/$TASK/test" \
  --output-dir "outputs/inference/$TASK/vpt-dpo" \
  --task "$TASK" --split test \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.6 \
  --max-model-len 65536 --max-tokens 128
```

All three conditions run by default. Outputs include per-case predictions, condition metrics and `summary.json`. Use `--help` on each entry point for additional options.

## Repository Structure

```text
.
├── train.py                      # Training worker
├── train_select.py               # Training and validation-based checkpoint selection
├── evaluate_vllm.py               # VPT adapter evaluation
├── evaluate_zero_shot_vllm.py     # Base-model evaluation
├── vpt/                          # Visual prompts, restricted routing and DPO
├── common/                       # Data loading, sampling, training and metrics
├── configs/
│   ├── binary_classification/    # ICU admission: SFT and sequential DPO
│   └── multiple_choice/          # Deterioration: SFT, sequential DPO and fresh DPO
├── examples/                     # Example JSONL data, images and smoke configurations
├── scripts/smoke_run.sh           # Two-step SFT → DPO → evaluation check
└── requirements.txt              # Dependency versions
```
