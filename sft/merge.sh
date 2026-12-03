#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

swift export \
  --model "${BASE_MODEL:?Set BASE_MODEL to the model ID or path}" \
  --adapters "${SFT_ADAPTER:?Set SFT_ADAPTER to the LoRA checkpoint directory}" \
  --merge_lora true \
  --output_dir "${SFT_MERGED_MODEL:-$repo_dir/models/sft-merged}"
