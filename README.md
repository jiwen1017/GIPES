# GIPES

GIPES answers multi-step, spatially constrained questions about points of interest (POIs). It combines structured place queries with semantic search over reviews and owner replies, using places found in earlier steps as search centers for later ones. The final answer cites the selected evidence.

![GIPES framework showing the spatial corpus, iterative retrieval, and multi-role supervised fine-tuning](fig/GIPES-framework.png)

## Setup

Install uv and run `uv sync --locked`. The project supports Python 3.12 or later and defaults to Python 3.13. Copy `.env.example` to `.env` and set the Ollama embedding endpoint and the OpenAI-compatible model endpoint for your deployment. The commands below enable the optional dependencies for training and serving as needed (use `--extra bertscore` when running `eva/bertscore/run.py`).

## Build the index

Download `pois.json` and `reviews.jsonl` and place them under `data/corpus/`. Run these commands from the repository root. [GIPES POI Corpus on Hugging Face](https://huggingface.co/datasets/jiwen1017/GIPES)

```bash
uv run python prepare_corpus.py
uv run python main.py ingest --progress
uv run python main.py index --batch-size 64 --concurrency 8 --progress
uv run python main.py status
```

The preparation script generates evidence records and an import manifest from the downloaded files. For the published corpus, the index is complete when `manifest.complete` is true and Qdrant contains 435,604 points, including its manifest point. Rerun the index command to resume an interrupted build. The index commands and batch runner use `runtime/` by default. Set `POI_RUNTIME_DIR` in `.env` to use a different directory.

## Training

Run LoRA supervised fine-tuning from the repository root on a GPU host. The `sft` extra installs ms-swift and the Qwen3.5 training dependencies. The training script reads `data/train.jsonl` and `data/validation.jsonl` and gives extra loss weight to retrieval decisions and selected evidence IDs. See the [ms-swift setup guide](https://github.com/modelscope/ms-swift#installation) and the [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B).

```bash
export BASE_MODEL=/path/to/Qwen3.5-9B
uv run --locked --extra sft bash sft/train.sh
```

Checkpoints are saved under `runs/sft/` by default. Set `SFT_ADAPTER` to the checkpoint directory you want to deploy and merge it with the same base model. The merged model is saved to `models/sft-merged/` by default. Set `SFT_MERGED_MODEL` to override this path for both merging and serving.

```bash
export SFT_ADAPTER=/path/to/checkpoint
uv run --locked --extra sft bash sft/merge.sh
```

## Inference

### Serve the model

The `serve` extra installs vLLM on Linux GPU hosts with `x86_64` or `aarch64` and Python 3.12–3.14. Start the OpenAI-compatible server and leave it running. See the [vLLM GPU setup guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

```bash
uv run --locked --extra serve bash sft/infer.sh
```

The script serves `qwen3.5-9B` at `http://localhost:9000/v1`, matching `.env.example`. For an existing model server, set `POI_LLM_BASE_URL` and `POI_LLM_MODEL` in `.env`. Keep the Ollama embedding endpoint available for review retrieval.

### Run GIPES

After building the index, ask a question from another terminal. The coordinates provide the initial search center.

```bash
uv run python main.py ask \
  "Find a quiet cafe with Wi-Fi within 2 km, then find a park within 1 km of that cafe." \
  --lat 47.76 --lon -122.21 --radius-m 2000
```

For batch inference on `data/test.jsonl`, start with three questions and use a new output directory for the full 800-question run. The runner saves answers and retrieval traces under each output directory.

```bash
uv run python eva/run.py --output-dir runs/smoke --limit 3
uv run python eva/run.py --output-dir runs/main --concurrency 8 --max-retrievals 5
```

