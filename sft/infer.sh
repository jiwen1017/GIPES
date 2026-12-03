#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

vllm serve "${SFT_MERGED_MODEL:-$repo_dir/models/sft-merged}" \
    --served-model-name qwen3.5-9B \
    --port 9000 \
    --host 0.0.0.0 \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 16384 \
    --language-model-only \
    --reasoning-parser qwen3
