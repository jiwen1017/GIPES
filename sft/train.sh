#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

swift sft \
    --model "${BASE_MODEL:?Set BASE_MODEL to the model ID or path}" \
    --tuner_type lora \
    --dataset "$repo_dir/data/train.jsonl" \
    --val_dataset "$repo_dir/data/validation.jsonl" \
    --external_plugins "$repo_dir/sft/plugins/poi_loss_scale.py" \
    --loss_scale default+ignore_empty_think+poi_decision_2x \
    --torch_dtype bfloat16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 8e-5 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 32 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 3 \
    --logging_steps 20 \
    --max_length 4096 \
    --output_dir "${SFT_OUTPUT_DIR:-$repo_dir/runs/sft}" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --attn_impl sdpa \
    --add_non_thinking_prefix true
