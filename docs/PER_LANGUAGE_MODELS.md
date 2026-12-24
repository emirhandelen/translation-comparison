# Per-language best open-weight model vs Google Translate

Yes: the right setup is to let **each language use its own open-weight model** and compare
that model head-to-head with Google NMT on the same segments. The final comparison is then:

- `google_nmt` — same Google Cloud Translation NMT baseline for every language
- `open_weight_best` — per-language winner (for example a different model for Swahili, Arabic
  and Turkish)

There is no published table that crowns a per-language winner for our exact setup (Swahili,
Arabic, Turkish → English, social/consumer text, 2026 open-weight models). The tables below
give the strongest candidates and the evidence; the tournament in this repo picks the winner
from **your** data.

## Candidate landscape (as of December 2026)

| Candidate | Params | Languages relevant here | License | Why it is a candidate |
|---|---|---|---|---|
| **Tencent Hy-MT3-7B** | 7B | Swahili, Arabic, Turkish (102 languages) | Apache-2.0 | Translation-specialized; Hy-MT3 added Swahili and 63 other lower-resource languages; report says the 7B model surpasses DeepSeek-V4.1-Flash and all translation-specialized baselines on its average, with strong low-resource FLORES gains. Practical on a 24 GB GPU. |
| **Tencent Hy-MT3-30B-A3B** | 30B MoE (3B active) | Swahili, Arabic, Turkish | Apache-2.0 | Larger sibling; report's best non-thinking model overall, including low-resource FLORES. Best-quality candidate if VRAM/quantization allows. |
| **IndexTeam/Index-Translate-9B** | 9B | Swahili, Arabic (incl. Egyptian/Moroccan), Turkish (150 languages) | Apache-2.0 | Translation-specialized (Qwen3.5 base); strong FLORES COMET-22 (0.8789) and low-resource FLORES_minor COMET-22 (0.7992); supports instruction/constraint following and meme/social style. |
| **IndexTeam/Index-Translate-35B-A3B-preview** | 35B MoE (3B active) | Swahili, Arabic (incl. dialects), Turkish | Apache-2.0 | Preview larger sibling; highest FLORES COMET-22 (0.8794) and low-resource FLORES_minor COMET-22 (0.8168) in its report. Needs a bigger GPU or quantization. |
| **google/translategemma-27b-it** | 27B | Swahili, Arabic (incl. Egyptian/Moroccan), Turkish (SFT coverage; 55 WMT24++ pairs) | Gemma license (gated) | Google's open-weight translation model based on Gemma 3. Strong WMT24++ results, including English→Swahili (MetricX 4.45 for 27B) and English→Turkish (4.18). Gated; needs HF license acceptance. |
| **Helsinki-NLP/opus-mt-tc-big-ar-en** | ~230M | Arabic → English | CC-BY-4.0 | Dedicated OPUS-MT model; FLORES-101 BLEU 42.6, Tatoeba 47.3; tiny, fast, permissive license. |
| **Helsinki-NLP/opus-mt-tc-big-tr-en** | ~230M | Turkish → English | CC-BY-4.0 | Dedicated OPUS-MT model; FLORES-101 BLEU 37.6, Tatoeba 57.6; tiny, fast, permissive license. |
| **facebook/nllb-200-3.3B** | 3.3B | Swahili, Arabic (MSA/Egyptian/Moroccan), Turkish | CC-BY-NC-4.0 | Proven multilingual baseline; official FLORES-200 chrF++: sw→en 65.0, ar→en 65.8, tr→en 63.9. Non-commercial license. |
| **facebook/seamless-m4t-v2-large** | 2.3B | Swahili, Arabic (MSA/Egyptian/Moroccan), Turkish | CC-BY-NC-4.0 | Older but strong multilingual model with explicit dialect support. Non-commercial license. |

### What about language-specific models?

- **Swahili:** there is no widely adopted, strong Swahili-only open-weight translation model.
  The dedicated options found on Hugging Face are small/low-evidence (e.g. Masakhane M2M-100
  418M news fine-tunes, small community models). `Helsinki-NLP/opus-mt-swc-en` is **Congo
  Swahili (`swc`)**, not standard Swahili (`swh`), and should not be treated as a drop-in
  Swahili champion. Modern translation-specialized multilingual models (Hy-MT3, Index-Translate,
  TranslateGemma, NLLB) are the credible open-weight candidates.
- **Arabic:** dedicated OPUS-MT `ar-en` is a legitimate fast baseline, but it is a small
  ~230M model and likely trails the 2026 translation-specialized models on social text. General
  Arabic-centric LLMs (Aya, Jais, Fanar, ALLaM, ...) are not translation-specialized and are not
  in the default tournament; they can be added via the `openai_compatible` provider if you want
  to test them. For **Egyptian/Moroccan Arabic**, also include `nllb_3_3b`, `seamless_v2`,
  `index_translate_9b` and `translategemma_27b` (all list dialect coverage); Hy-MT3 lists Arabic
  as one language without separate dialect codes.
- **Turkish:** dedicated OPUS-MT `tr-en` is a strong tiny baseline; the larger
  translation-specialized models are the main quality contenders.

## Provisional picks (before running your tournament)

These are **priors from published evidence**, not final answers:

| Language | Provisional open-weight pick | Main challengers to test |
|---|---|---|
| Swahili → English | `hy_mt3_7b` (or `hy_mt3_30b_a3b` with enough VRAM) | `index_translate_9b` / `index_translate_35b_a3b`, `translategemma_27b`, `nllb_3_3b` |
| Arabic MSA → English | `hy_mt3_7b` (or `hy_mt3_30b_a3b`) | `index_translate_9b` / `index_translate_35b_a3b`, `translategemma_27b`, `opus_mt_ar_en`, `nllb_3_3b` |
| Egyptian / Moroccan Arabic → English | `index_translate_9b` or `translategemma_27b` | `nllb_3_3b`, `seamless_v2`, `hy_mt3_7b` |
| Turkish → English | `hy_mt3_7b` (or `hy_mt3_30b_a3b`) | `index_translate_9b` / `index_translate_35b_a3b`, `translategemma_27b`, `opus_mt_tr_en`, `nllb_3_3b` |

The selection script chooses the highest-scoring candidate **per language pair** on your
references. If different models win for Swahili, Arabic and Turkish, the final
`open_weight_best` row uses a different model for each language automatically.

## How to run the per-language tournament

All commands assume the CUDA machine setup from [RUNNING.md](../RUNNING.md).

### 1. Start with the fast local candidates

Install the local extras and verify CUDA:

```bash
uv pip install --python .venv/bin/python -e ".[local]"
uv pip install --python .venv/bin/python -e ".[seamless]"   # only if testing seamless_v2
.venv/bin/mtbench check-env --config configs/per_language.yaml --require-cuda
```

Run Google + NLLB + Seamless + OPUS-MT (no vLLM needed). `--run-name` keeps everything in one
place; OPUS-MT providers only process their own language (`source_langs` filter):

```bash
.venv/bin/mtbench run --config configs/per_language.yaml \
  --run-name per_language_tournament \
  --providers google_nmt,nllb_3_3b,seamless_v2,opus_mt_ar_en,opus_mt_tr_en
```

If you want a lighter run, drop `nllb_3_3b` and/or `seamless_v2`; keep `google_nmt` because it
is the baseline. Google results are cached, so later runs reuse them.

### 2. Run vLLM translation models one at a time

On a single GPU, serve **one model at a time** on port 8000, run its provider into the same
`--run-name`, then stop the server and start the next model. Each provider writes its own
`raw/<provider>.jsonl` and `cache/<provider>.jsonl`.

```bash
# Example: Hy-MT3-7B (recommended first vLLM candidate)
vllm serve tencent/Hy-MT3-7B --port 8000
# in another terminal:
.venv/bin/mtbench run --config configs/per_language.yaml \
  --run-name per_language_tournament \
  --providers google_nmt,hy_mt3_7b
# stop vLLM (Ctrl-C), then start the next model
```

Repeat with any of:

| Provider name | vLLM model | Notes |
|---|---|---|
| `hy_mt3_7b` | `tencent/Hy-MT3-7B` | Apache-2.0; best practical first pick |
| `hy_mt3_30b_a3b` | `tencent/Hy-MT3-30B-A3B` | Apache-2.0; larger GPU / FP8 / GGUF |
| `index_translate_9b` | `IndexTeam/Index-Translate-9B` | Apache-2.0; Chinese prompt is preconfigured |
| `index_translate_35b_a3b` | `IndexTeam/Index-Translate-35B-A3B-preview` | Apache-2.0; preview, larger GPU |
| `translategemma_12b` | `google/translategemma-12b-it` | Gemma license/gated; accept license + HF_TOKEN on server |
| `translategemma_27b` | `google/translategemma-27b-it` | Gemma license/gated; stronger/larger |

The model card for Hy-MT3 recommends building a recent vLLM from source for best support. For
TranslateGemma, make sure the server's chat template supports the structured message format
(the provider sends `source_lang_code`, `target_lang_code` and `text` automatically).

If you have multiple GPUs, you can run several vLLM servers on different ports and change each
provider's `base_url`; otherwise keep one port and run sequentially. Background runs work the
same way (see [RUNNING.md](../RUNNING.md)); run vLLM under `tmux`/`nohup` too.

### 3. Pick the best model per language and build the final comparison

```bash
.venv/bin/python scripts/select_best_per_language.py \
  --run-dir results/per_language_tournament \
  --metric chrf
```

- `--metric chrf` (default) uses corpus chrF++; `--metric bleu` uses BLEU; `--metric comet`
  requires `uv pip install -e ".[comet]"` and downloads `Unbabel/wmt22-comet-da`.
- `--candidates hy_mt3_7b,index_translate_9b,...` restricts the candidates; by default every
  non-baseline provider in `raw/` is considered.
- Candidate providers only need to have run on the pair they are being considered for; a model
  that did not run on a language is skipped for that language.

Outputs go to `results/per_language_tournament/best_per_language/`:

- `best_per_language.md` — selected model per pair + candidate leaderboards
- `best_models.csv` / `best_models.json` — machine-readable selections
- `report.html` / `report.md` — final comparison with providers **`google_nmt`** vs
  **`open_weight_best`**, including paired bootstrap comparisons, per-language model names,
  entity/script diagnostics, latency and cost
- `summary.csv`, `predictions.csv`, `failures.csv`, `report.json`

In the final report, the per-language table has a **Model** column showing which open-weight
model was selected for that language; the overall `open_weight_best` row aggregates different
models and should be read together with that table.

### 4. Use your own social data

Replace the FLORES pilot with your own JSONL (see [data/README.md](../data/README.md)):

```bash
.venv/bin/mtbench run --config configs/per_language.yaml \
  --data data/my_social_set.jsonl \
  --run-name per_language_social \
  --providers google_nmt,nllb_3_3b,opus_mt_ar_en,opus_mt_tr_en
# ... run vLLM candidates into the same run-name ...
.venv/bin/python scripts/select_best_per_language.py \
  --run-dir results/per_language_social --metric chrf
```

References are required for automatic selection. If your social data has no English references,
chrF/BLEU/COMET are unavailable and the selector cannot choose a winner; in that case use a
blind native-speaker review (or add references) before making the final choice.

## Hardware notes

- **24 GB GPU:** `hy_mt3_7b` (bf16 ~15 GB + KV cache) and `index_translate_9b` (card estimates
  ~24 GB bf16) are the practical main candidates; `nllb_3_3b`, `seamless_v2`, OPUS-MT and
  `translategemma_12b` are also feasible. `hy_mt3_30b_a3b`, `index_translate_35b_a3b` and
  `translategemma_27b` need a larger GPU or quantized/FP8 serving.
- **48–80 GB GPU:** the 30B–35B MoE and 27B candidates fit in bf16; test them if you want the
  maximum-quality pick.
- **Small VRAM:** start with `hy_mt3_7b` + `index_translate_9b` + `opus_mt_ar_en`/`tr_en` +
  `nllb_3_3b`; use `nllb_600m` only if 3.3B does not fit.
- Prices/throughput for vLLM depend on your hardware; set `compute_usd_per_hour` on those
  providers if you want a compute-cost estimate in the report.

## Licenses and data caveats

| Model | License | Commercial use? |
|---|---|---|
| Tencent Hy-MT3 (1.8B/7B/30B-A3B) | Apache-2.0 | Yes, with license terms |
| Index-Translate (2B/9B/35B-A3B) | Apache-2.0 | Yes, with license terms |
| TranslateGemma (4B/12B/27B) | Gemma Terms of Use | Subject to Gemma terms; gated |
| Helsinki-NLP OPUS-MT big | CC-BY-4.0 | Yes with attribution |
| NLLB-200 | CC-BY-NC-4.0 | Non-commercial |
| SeamlessM4T-v2 | CC-BY-NC-4.0 | Non-commercial |

Published benchmark evidence is mostly on FLORES (news/travel) and different metrics
(TransRubric, COMET-22, MetricX, BLEU), so it cannot tell us which model wins on your
tweets/comments. That is why the tournament + `select_best_per_language.py` exists.

## Sources

- Hy-MT3 model card and report: <https://huggingface.co/tencent/Hy-MT3-7B>, <https://arxiv.org/abs/2611.27673>
- Index-Translate model card and report: <https://huggingface.co/IndexTeam/Index-Translate-9B>, <https://arxiv.org/abs/2609.40181>
- TranslateGemma model card and report: <https://huggingface.co/google/translategemma-27b-it>, <https://arxiv.org/abs/2601.09012>
- OPUS-MT big models: <https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-ar-en>, <https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-tr-en>
- NLLB-200 model card / metrics: <https://huggingface.co/facebook/nllb-200-3.3B>
- SeamlessM4T-v2: <https://huggingface.co/facebook/seamless-m4t-v2-large>
