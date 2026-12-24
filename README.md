# Translation benchmark: Google Cloud Translation vs local Hugging Face models

This repo compares **Google Cloud Translation** with **local Hugging Face models** for
translating social posts, comments, tweets and similar consumer text into English.

> **Running on a CUDA GPU machine?** Follow the step-by-step guide in
> [RUNNING.md](RUNNING.md) (setup, CUDA verification, background runs, models, and
> troubleshooting).
>
> **Looking for existing benchmark tables?** See
> [docs/EXISTING_COMPARISONS.md](docs/EXISTING_COMPARISONS.md) for published Google Translate
> vs NLLB / LLM comparisons (with caveats), and why we still need to run our own comparison.
>
> **Want a different open-weight model per language?** See
> [docs/PER_LANGUAGE_MODELS.md](docs/PER_LANGUAGE_MODELS.md) for the per-language candidates
> (Hy-MT3, Index-Translate, TranslateGemma, OPUS-MT, NLLB, Seamless), the tournament workflow,
> and the `google_nmt` vs `open_weight_best` comparison.

The first pilot covers **Swahili, Arabic (MSA) and Turkish -> English**. The config also
defines Egyptian and Moroccan Arabic and is easy to extend to other languages.

## What is in the repo

| Piece | What it does |
|---|---|
| `src/mtbench/` | Benchmark harness: data loading, provider adapters, incremental cache, metrics, paired comparisons, reports |
| `configs/pilot.yaml` | Language mappings, providers, pricing, metrics and report settings |
| `configs/per_language.yaml` | Candidates for per-language best-model selection (Google + open-weight translation models) |
| `docs/PER_LANGUAGE_MODELS.md` | Per-language model landscape, tournament workflow, and `google_nmt` vs `open_weight_best` report |
| `scripts/select_best_per_language.py` | Picks the best open-weight model per language pair and builds the final comparison report |
| `data/flores_pilot.jsonl` | 450-segment FLORES-200 sanity-check set (150 each for Swahili/Arabic/Turkish -> English) |
| `data/social_smoke.jsonl` | 9 synthetic social-style examples for pipeline checks only |
| `data/README.md` | JSONL schema and guidance for collecting the real social-media test set |
| `scripts/build_flores_pilot.py` | Reproducibly rebuild the FLORES pilot sample |
| `tests/` | Unit and integration tests (no API calls or model downloads needed) |

### Providers

| Provider name | What it is | Notes |
|---|---|---|
| `google_nmt` | Google Cloud Translation - Basic (v2), NMT model | First 500k input chars/month free on a billing-enabled GCP project; then $20/M chars. Needs `GOOGLE_TRANSLATE_API_KEY`. |
| `nllb_600m` | `facebook/nllb-200-distilled-600M` via local `transformers` | CPU-runnable (slow), GPU recommended. CC-BY-NC-4.0. |
| `nllb_3_3b` | `facebook/nllb-200-3.3B` via local `transformers` | Better quality, needs a GPU. CC-BY-NC-4.0. Disabled by default. |
| `seamless_v2` | `facebook/seamless-m4t-v2-large` text-to-text | 2.3B params, needs `[seamless]` extra. CC-BY-NC-4.0. Disabled by default. |
| `qwen3_8b` | Any HF LLM behind a local OpenAI-compatible server (vLLM, SGLang, llama.cpp, Ollama) | Harness does not load LLM weights; you run the server on your GPU. Disabled by default. |

> **Why not use Hugging Face serverless inference?** Several of these checkpoints are not
> deployed on Hugging Face's serverless inference (the model cards show "This model isn't
> deployed"). Running locally or via your own endpoint avoids per-token provider limits and
> keeps the text on your infrastructure. You can also point the `openai_compatible` provider at
> a hosted OpenAI-compatible endpoint if you prefer.

### Verified on this machine

- **NLLB-600M** was loaded and run locally on CPU (24 cores, 14 GB RAM, fp32, 4 beams):
  model load took ~4 s; FLORES sentences took ~4 s each; short social examples took ~2.3 s each.
  The 450-segment FLORES pilot would take roughly 20–30 minutes on CPU, so use your GPU compute
  for full runs and larger models.
- Example (FLORES, Swahili -> English):
  `"Sasa tuna panya wenye umri wa miezi minne..."` -> `"We now have four-month-old diabetic-free mice that used to have diabetes", he added.`
- On the synthetic social smoke set, NLLB showed exactly the failure modes the diagnostics are
  designed to catch: it translated `#huduma` -> `#service` and `#kargo` -> `#cargo` (hashtags
  not preserved), dropped `@متجر_الشام` and an emoji in Arabic examples, and omitted the second
  sentence of one Turkish post. These are **smoke observations, not benchmark results**.
- **SeamlessM4T-v2**'s processor call was verified with `transformers` 5.x (the `[seamless]`
  extra now includes `protobuf` and `tiktoken`, which its tokenizer needs). Full generation was
  not run on this CPU-only machine because the checkpoint is 2.3B parameters.
- **OPUS-MT Arabic → English** (`Helsinki-NLP/opus-mt-ar-en`, same family as the
  `opus-mt-tc-big-ar-en` candidate) was loaded and translated on CPU; the `hf_seq2seq_local`
  provider includes a fallback for legacy `.bin` checkpoints under PyTorch 2.6+.
- **Language-specific fine-tunes** were smoke-tested on CPU: `miscovery/arabic-egyptian-to-english-77m`
  translated both Egyptian and MSA social examples well; `Rogendo/sw-en` produced a poor
  translation of a Swahili social example (`huduma` → "ministry"), which is why specialized
  models are tested rather than assumed to win.
- **Google NMT has not been run yet** because no API key is configured in this workspace.
  Once `GOOGLE_TRANSLATE_API_KEY` is set, the same harness will run it and produce paired
  comparisons.

## Quick start

Use Python 3.10–3.12 for the local-model stack; this repo was developed with Python 3.11.
(The system Python here is 3.14; `.venv` uses 3.11.)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env
# Edit .env and add GOOGLE_TRANSLATE_API_KEY (and HF_TOKEN if you use gated models)
```

Check the environment, providers and data:

```bash
.venv/bin/mtbench check-env --config configs/pilot.yaml
.venv/bin/mtbench list-providers --config configs/pilot.yaml
.venv/bin/mtbench validate-data --config configs/pilot.yaml --data data/flores_pilot.jsonl
```

## CUDA / GPU setup

The local HF providers (`nllb_local`, `seamless_local`) use PyTorch and automatically select
CUDA when `device: auto` and CUDA is usable. Google NMT is an API and needs no GPU. Local LLMs
(vLLM/SGLang/llama.cpp) use CUDA through their own server.

**This workspace machine has no usable CUDA GPU**: `nvidia-smi` cannot reach a driver, there is
no `/dev/nvidia*`, and the installed PyTorch is CPU-only (`2.16.0+cpu`). To run on CUDA, use your
CUDA machine (or expose the GPU/driver to this environment).

On the CUDA machine:

```bash
# 1. Install the CUDA build of PyTorch matching your driver.
#    Pick the right index URL from https://pytorch.org/get-started/locally/
#    (example uses cu124; cu126/cu128/etc. may fit your driver better).
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124

# 2. Verify that PyTorch sees the GPU. Exits 1 if CUDA is not usable.
.venv/bin/mtbench check-env --config configs/pilot.yaml --require-cuda

# 3. Optional local-model dependencies
uv pip install --python .venv/bin/python -e ".[local]"     # NLLB
uv pip install --python .venv/bin/python -e ".[seamless]"  # SeamlessM4T-v2
```

`check-env` prints the PyTorch/CUDA build, GPU name and VRAM, optional packages, credential
presence (never values), and each provider's configured device. With `device: auto` the
providers use CUDA when available; with `device: cuda` they fail with a clear error if CUDA is
not available. `nllb_600m` fits comfortably on a modest GPU; `nllb_3_3b`, `seamless_v2`, and
8B+ LLMs need more VRAM.

## Running in the background

Yes. `mtbench run` is non-interactive, prints progress, and caches every completed segment, so
it is designed to be run in the background. Use `nohup`, `tmux`, or `screen` so it survives
terminal/SSH disconnects:

```bash
mkdir -p results/logs

nohup .venv/bin/mtbench run --config configs/pilot.yaml \
  --providers google_nmt,nllb_3_3b,seamless_v2 \
  > results/logs/full_run.log 2>&1 &

echo $! > results/logs/full_run.pid
tail -f results/logs/full_run.log
```

Or with tmux:

```bash
tmux new -s mtbench
# inside tmux:
.venv/bin/mtbench run --config configs/pilot.yaml --providers google_nmt,nllb_3_3b
# detach with Ctrl-b then d; reattach with: tmux attach -t mtbench
```

If a background run is interrupted, run the same command again: completed segments are read
from `results/<run_name>/cache/<provider>.jsonl` and skipped. Raw results are written to
`results/<run_name>/raw/<provider>.jsonl` after each provider finishes. Do not run two
processes for the same provider and run name at the same time. For multiple GPUs, you can run
different providers concurrently with different `CUDA_VISIBLE_DEVICES` and the same
`--run-name` (each writes its own provider cache/raw file), then run
`mtbench report --config ... --run-name ...` to combine them; on a single GPU, sequential is
simpler and avoids VRAM contention.

The runner translates one segment at a time so latency numbers are per-request. That is fine
for a few hundred to a few thousand segments; for much larger datasets we can add a batched
throughput mode.

### 1. Run the free Google NMT baseline

You need a GCP project with billing enabled (the free tier still requires a billing account),
the Cloud Translation API enabled, and an API key. Put the key in `.env` as
`GOOGLE_TRANSLATE_API_KEY`.

```bash
# Smoke test on 10 segments first
.venv/bin/mtbench run --config configs/pilot.yaml --providers google_nmt --limit 10 --run-name google_smoke

# Full FLORES pilot (450 segments, ~57k input chars - well inside the 500k/month free tier)
.venv/bin/mtbench run --config configs/pilot.yaml --providers google_nmt
```

If you do not have a key yet, `mtbench run` fails cleanly with a message naming the missing
environment variable.

### 2. Run NLLB locally

```bash
uv pip install --python .venv/bin/python -e ".[local]"
# If you have an NVIDIA GPU, install the torch build matching your CUDA version first:
#   uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
.venv/bin/mtbench run --config configs/pilot.yaml --providers nllb_600m --limit 10 --run-name nllb_smoke
```

Then run the full comparison (Google + NLLB):

```bash
.venv/bin/mtbench run --config configs/pilot.yaml --providers google_nmt,nllb_600m
```

`device: auto` picks CUDA, then MPS, then CPU. `dtype: auto` uses bf16/fp16 on GPU and fp32 on
CPU. On the current machine there is no CUDA GPU (integrated Radeon, 14 GB RAM), so 600M is
runnable on CPU but slow; run 3.3B, Seamless, and LLMs on your GPU compute.

For larger NLLB, enable `nllb_3_3b` in the config and pass `--providers google_nmt,nllb_3_3b`.

### 3. Run SeamlessM4T-v2 (optional)

```bash
uv pip install --python .venv/bin/python -e ".[seamless]"
# set enabled: true for seamless_v2 in configs/pilot.yaml
.venv/bin/mtbench run --config configs/pilot.yaml --providers google_nmt,seamless_v2
```

### 4. Run an open LLM from Hugging Face (optional)

Start a local OpenAI-compatible server, for example with vLLM:

```bash
vllm serve Qwen/Qwen3-8B --port 8000
```

Enable `qwen3_8b` in `configs/pilot.yaml` (or make a copy of the config), make sure `model`
matches the served model name, and run:

```bash
.venv/bin/mtbench run --config configs/pilot.yaml --providers google_nmt,qwen3_8b
```

For Qwen3, disable thinking mode so the output is only the translation by uncommenting
`extra_body.chat_template_kwargs.enable_thinking: false` in the config (supported by
vLLM/SGLang; other servers may ignore it). Gemma 3 and other HF LLMs work the same way if your
server exposes them; gated models require accepting their license on Hugging Face and logging
in to the server.

### 5. Recompute reports without calling providers

After editing metric settings or enabling COMET, rebuild reports from cached raw results:

```bash
.venv/bin/mtbench report --config configs/pilot.yaml
```

## Real data: the part that matters most

FLORES is **news/travel/Wikijunior text**, not tweets or comments. It is only a sanity check
and a way to debug the harness. For the actual decision, add 100–300 real, anonymized
posts/comments per language with English references (see `data/README.md`).

A quick way to try the social pipeline before real data arrives:

```bash
.venv/bin/mtbench run --config configs/pilot.yaml \
  --data data/social_smoke.jsonl --run-name social_smoke --providers nllb_600m
```

`social_smoke.jsonl` is synthetic and its references need native review; do not report its
numbers as benchmark results.

To add your own file, either edit `data.paths` in the config or pass
`--data data/my_social_set.jsonl`. You can pass `--data` multiple times. Records are validated
against the `languages` mapping in the config; add any new language there first.

## What the reports contain

Every run writes to `results/<run_name>/`:

- `report.html` / `report.md` — overall, per-language and paired-comparison tables
- `summary.csv` — one row per provider × language pair
- `overall.csv` — one row per provider (macro quality, pooled latency/cost)
- `predictions.csv` — every source, reference and hypothesis, with per-segment chrF, for review
- `failures.csv` — errors and empty outputs
- `report.json` — all metrics and comparisons
- `raw/<provider>.jsonl` — raw provider outputs, timings and usage
- `cache/<provider>.jsonl` — incremental cache; reruns skip completed segments

### Metrics

- **chrF++** (sacrebleu, corpus-level, `word_order=2`, `tokenize=none`, lowercase) — primary
  automatic quality metric; more robust than BLEU for morphologically rich languages.
- **BLEU** — secondary; whitespace tokenization, no language-specific tokenizer.
- **COMET** — optional (`metrics.compute_comet: true`, install `[comet]`); reference-based
  `Unbabel/wmt22-comet-da` by default. Check that it works for Swahili before relying on it.
- **Paired comparison vs. baseline** — on the same segments, sentence-level chrF++ difference
  with a 95% bootstrap CI. `Significant?` is yes when the CI excludes zero. Corpus chrF++ delta
  is shown alongside. This is a diagnostic, not a substitute for human review.
- **Diagnostics for social text** — script compliance (e.g. Arabic source -> English must be
  Latin script, not untranslated Arabic), identical-to-source rate (catches untranslated
  Swahili/Turkish), preservation of numbers, URLs, emails, @mentions, #hashtags and emojis,
  length ratio, failures.
- **Operations** — p50/p95 latency (single-stream, excludes cached/failed calls), chars/sec,
  input chars, gross cost, estimated cost after the Google free allowance, and cost per 1M
  input chars. Local compute is $0 unless `compute_usd_per_hour` is set.

### Caveats

- FLORES is not social media and may be in LLM training data; treat its scores as optimistic,
  especially for LLMs.
- Automatic metrics do not measure **consumer intent preservation**. For that, inspect
  `predictions.csv` and have native speakers rate a blind, stratified sample (adequacy,
  fluency, intent preserved, entity/number accuracy). An LLM-judge mode is not wired in yet.
- Entity-presence checks are diagnostics: a number written as a word or a URL reformatted by
  the translator will be counted as missing.
- **Licenses:** NLLB-200 and SeamlessM4T-v2 checkpoints are CC-BY-NC-4.0 (non-commercial).
  FLORES-200 is CC-BY-SA 4.0. Google Cloud Translation is under Google Cloud terms. Check all
  of these against your production use.
- The Google free tier is the NMT model's 500k input chars/month credit; Google's Translation
  LLM is priced separately (input + output characters) and is not enabled in this pilot.

## Configuration reference

`configs/pilot.yaml` is commented. Key knobs:

- `languages.<key>`: `google`, `nllb`, `seamless` codes and `script`.
- `providers.<name>`: `type` (`google_nmt`, `nllb_local`, `seamless_local`,
  `openai_compatible`), `enabled`, model/endpoint settings, pricing.
- `metrics`: chrF/BLEU/COMET switches, tokenization, lowercase.
- `report`: baseline provider, bootstrap samples, confidence, seed.
- `data`: paths and optional `source_langs`, `target_langs`, `domains` filters.

## Tests

```bash
.venv/bin/pytest -q
```

Tests use fake providers/sessions and do not require API keys, GPUs or model downloads.

## What is still needed for the real comparison

1. **Real social data** — 100–300 anonymized posts/comments per language, with English
   references (or budget for native-speaker review). This is the biggest driver of usefulness.
2. **Final language list** — Swahili, Arabic and Turkish are wired in; tell us the rest
   (e.g. Somali, Amharic, Hausa, Oromo, Urdu) and we will add provider codes and check model
   coverage.
3. **Google API key** — a GCP project with billing enabled and Cloud Translation API access.
4. **GPU details** — GPU model/VRAM, CUDA version, and how you launch jobs on your compute, so
   we can pick which local models fit and provide exact commands.
