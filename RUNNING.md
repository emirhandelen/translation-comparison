# Running on a GPU machine

This is the step-by-step guide for running the benchmark on an NVIDIA CUDA machine. For the
project overview and metric definitions, see [README.md](README.md).

The harness supports:

- **Google Cloud Translation NMT** (API, no GPU needed)
- **NLLB-200 600M / 3.3B** locally on CUDA with PyTorch + `transformers`
- **SeamlessM4T-v2-large** locally on CUDA with PyTorch + `transformers`
- **Hugging Face LLMs** (Qwen3, Gemma 3, ...) served locally by vLLM / SGLang / llama.cpp / Ollama

> NLLB-200 and SeamlessM4T-v2 checkpoints are CC-BY-NC-4.0 (non-commercial). Check this against
> your intended use.

## 1. Prerequisites

On the GPU machine:

- NVIDIA GPU with a working driver (`nvidia-smi` should show the GPU)
- Python 3.10–3.12 (3.11 recommended) and [uv](https://docs.astral.sh/uv/)
- Git
- A Google Cloud Translation API key (for the Google baseline)

```bash
git clone https://github.com/emirhandelen/translation-comparison.git translation-project
cd translation-project
```

## 2. Create the environment

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Install a **CUDA-enabled** PyTorch build matching your driver. Do not keep the CPU-only wheel.
Pick the right index URL from <https://pytorch.org/get-started/locally/> (the example below uses
CUDA 12.4; `cu126`, `cu128`, etc. may fit your driver better):

```bash
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
```

Install the local-model dependencies:

```bash
# NLLB
uv pip install --python .venv/bin/python -e ".[local]"

# SeamlessM4T-v2 (optional; includes torchaudio, protobuf, tiktoken)
uv pip install --python .venv/bin/python -e ".[seamless]"
```

Verify CUDA and the environment. This command exits with status 1 if PyTorch cannot use CUDA:

```bash
.venv/bin/mtbench check-env --config configs/pilot.yaml --require-cuda
```

Expected output includes something like:

```
torch: 2.x.x+cu124 (CUDA build: 12.4)
CUDA available: yes
GPU 0: NVIDIA ... (xx.x GB VRAM)
```

The config uses `device: auto`, which selects CUDA when available. To require CUDA explicitly,
set `device: cuda` on `nllb_600m`, `nllb_3_3b`, and `seamless_v2` in `configs/pilot.yaml`.

## 3. Configure credentials

```bash
cp .env.example .env
# edit .env and set GOOGLE_TRANSLATE_API_KEY=...
```

To get a Google key:

1. Create/select a Google Cloud project with billing enabled.
2. Enable the **Cloud Translation API**.
3. Create an API key (restrict it to the Cloud Translation API).
4. Put it in `.env` as `GOOGLE_TRANSLATE_API_KEY`.

The NMT model has a free tier of **500,000 input characters per month** (applied as a monthly
credit; a billing account is still required). After that it is about $20 per 1M characters.
The harness applies this free allowance in its cost report. Google's separate Translation LLM is
not enabled in this pilot.

For gated Hugging Face models (for example Gemma), also set `HF_TOKEN` in `.env` after accepting
the model license on Hugging Face.

## 4. Smoke tests

Run 10 segments first to check credentials, model downloads, and CUDA:

```bash
# Google NMT only (no GPU used)
.venv/bin/mtbench run --config configs/pilot.yaml \
  --providers google_nmt --limit 10 --run-name google_smoke

# NLLB-600M on CUDA
.venv/bin/mtbench run --config configs/pilot.yaml \
  --providers nllb_600m --limit 10 --run-name nllb_smoke
```

Reports are written to `results/<run_name>/`. Open `results/google_smoke/report.html` or
`results/nllb_smoke/report.html` in a browser.

> Passing `--providers` runs those providers even if they are marked `enabled: false` in the
> config, as long as they are defined there. Without `--providers`, only providers with
> `enabled: true` run.

## 4b. Per-language best open-weight model

If you want a **different open-weight model per language** (for example, one model for Swahili,
another for Arabic, another for Turkish) compared as `google_nmt` vs `open_weight_best`, follow
[docs/PER_LANGUAGE_MODELS.md](docs/PER_LANGUAGE_MODELS.md). In short:

```bash
# 1. Run Google + local candidates (including language-specific fine-tunes)
.venv/bin/mtbench run --config configs/per_language.yaml \
  --run-name per_language_tournament \
  --providers google_nmt,nllb_3_3b,opus_mt_ar_en,opus_mt_tr_en,rogendo_sw_en,linguo_swh_en,miscovery_ar_eg_en,ckartal_tr_en

# 2. Serve a vLLM candidate (one model at a time on one GPU) and run its provider
vllm serve tencent/Hy-MT3-7B --port 8000
.venv/bin/mtbench run --config configs/per_language.yaml \
  --run-name per_language_tournament --providers google_nmt,hy_mt3_7b
# stop vLLM, serve the next model, e.g. IndexTeam/Index-Translate-9B, and run index_translate_9b
# (or google/translategemma-27b-it -> translategemma_27b)

# 3. Pick the best model per language and build the final comparison
.venv/bin/python scripts/select_best_per_language.py \
  --run-dir results/per_language_tournament --metric chrf
```

The final report is written to `results/per_language_tournament/best_per_language/` and
contains providers `google_nmt` and `open_weight_best`, with the selected model shown per
language.

## 5. Full FLORES pilot comparison

The pilot data has 450 segments (150 each for Swahili, Arabic MSA and Turkish -> English).

```bash
# Google NMT + NLLB-600M
.venv/bin/mtbench run --config configs/pilot.yaml \
  --providers google_nmt,nllb_600m
```

Add larger local models when you have enough VRAM:

```bash
# NLLB-600M + NLLB-3.3B + SeamlessM4T-v2 (make sure [seamless] is installed)
.venv/bin/mtbench run --config configs/pilot.yaml \
  --providers google_nmt,nllb_600m,nllb_3_3b,seamless_v2
```

Rough VRAM guidance (bf16, plus activations; use `check-env` to see your GPU):

| Model | Rough GPU need |
|---|---|
| NLLB-200 distilled 600M | ~4 GB+; 8 GB comfortable |
| NLLB-200 3.3B | ~12–16 GB+ |
| SeamlessM4T-v2-large (2.3B) | ~12–16 GB+ |
| 8B LLM via vLLM (bf16) | ~16 GB+; 24 GB comfortable |

If a model runs out of memory, use `nllb_600m`, lower `max_new_tokens`/`num_beams`, or move the
larger models to a bigger GPU.

## 6. Optional: compare a Hugging Face LLM (Qwen3 / Gemma)

The harness does not load LLM weights itself. Start an OpenAI-compatible server on the GPU:

```bash
vllm serve Qwen/Qwen3-8B --port 8000
```

Then, in `configs/pilot.yaml` under `qwen3_8b`:

- Make sure `model` matches the name served by vLLM (`Qwen/Qwen3-8B`).
- For Qwen3, uncomment `extra_body.chat_template_kwargs.enable_thinking: false` so the server
  returns only the translation, not reasoning text.

Run:

```bash
.venv/bin/mtbench run --config configs/pilot.yaml \
  --providers google_nmt,qwen3_8b
```

For Gemma 3 or another LLM, copy the `qwen3_8b` provider block, change `model`/`base_url`, and
use it the same way. Gated models require accepting the license and `HF_TOKEN`/`hf auth login`
on the server side.

## 7. Running in the background

`mtbench run` is non-interactive and caches every completed segment. It is designed to run in
the background and resume after interruption.

```bash
mkdir -p results/logs

nohup .venv/bin/mtbench run --config configs/pilot.yaml \
  --providers google_nmt,nllb_600m,nllb_3_3b,seamless_v2 \
  > results/logs/full_run.log 2>&1 &

echo $! > results/logs/full_run.pid
tail -f results/logs/full_run.log
```

Or use `tmux` so the run survives SSH disconnects:

```bash
tmux new -s mtbench
# run the command inside tmux; detach with Ctrl-b then d
# reattach later with: tmux attach -t mtbench
```

If a run stops early, rerun the same command. Completed segments are read from
`results/<run_name>/cache/<provider>.jsonl` and skipped. Raw outputs are written to
`results/<run_name>/raw/<provider>.jsonl` after each provider finishes.

Notes:

- Do not run two processes for the same provider and run name simultaneously.
- Use `--force` to ignore the cache and call providers again.
- To recompute reports without calling providers: `.venv/bin/mtbench report --config configs/pilot.yaml`.
- For multiple GPUs, run different providers concurrently with different `CUDA_VISIBLE_DEVICES`
  and the same `--run-name`; each writes its own provider cache/raw file. Then run
  `mtbench report --config configs/pilot.yaml --run-name <name>` to combine them. On one GPU,
  running sequentially is simpler.

## 8. Using your own social-media data

FLORES is general news text and is only a sanity check. For the real decision, add 100–300
anonymized tweets/posts/comments per language with English references. See
[data/README.md](data/README.md) for the JSONL schema.

```bash
.venv/bin/mtbench validate-data --config configs/pilot.yaml --data data/my_social_set.jsonl

.venv/bin/mtbench run --config configs/pilot.yaml \
  --data data/my_social_set.jsonl \
  --run-name social_pilot \
  --providers google_nmt,nllb_600m
```

If your data has no `reference` field, the run still reports script, entity-preservation,
latency, and cost diagnostics, but chrF/BLEU/COMET and paired quality comparisons will be `n/a`.
For consumer-intent evaluation, inspect `predictions.csv` and plan a blind native-speaker review
(or add an LLM judge).

## 9. Outputs

Every run writes to `results/<run_name>/`:

- `report.html` — best for reading; open in a browser
- `report.md` — same tables in Markdown
- `summary.csv` — per provider × language pair
- `overall.csv` — per provider (macro quality, pooled latency/cost)
- `predictions.csv` — source, reference, hypothesis, per-segment chrF, entity/script flags
- `failures.csv` — errors and empty outputs
- `report.json` — all metrics and paired comparisons
- `raw/<provider>.jsonl` — raw outputs, timings and token usage
- `cache/<provider>.jsonl` — resume cache

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA available: no` | Check `nvidia-smi`; install the CUDA PyTorch wheel matching your driver; re-run `check-env --require-cuda`. |
| `torch: ...+cpu` | You installed the CPU wheel. Reinstall from the PyTorch CUDA index. |
| `device='cuda' requested but CUDA is not available` | CUDA is not visible to the process; check driver/container GPU passthrough or use `device: auto`. |
| CUDA out of memory | Use `nllb_600m` or a larger GPU; reduce `max_new_tokens`/`num_beams`; run providers sequentially. |
| Google 403 / API key error | Enable Cloud Translation API and billing; check key restrictions; make sure `GOOGLE_TRANSLATE_API_KEY` is in `.env`. |
| `NLLB needs optional dependencies` | `uv pip install --python .venv/bin/python -e ".[local]"`. |
| Seamless tokenizer error about protobuf/tiktoken | `uv pip install --python .venv/bin/python -e ".[seamless]"`. |
| Gated model 401/403 | Accept the license on Hugging Face and set `HF_TOKEN` / log in on the server. |
| Run interrupted | Rerun the same command; cache skips completed segments. Use `--force` to redo everything. |
| `No records selected` | Check `data.paths`, `--data`, and the language/domain filters in the config. |

## 11. Tests

```bash
.venv/bin/pytest -q
```

Tests use fake providers and HTTP sessions; they do not need API keys, a GPU, or model downloads.
