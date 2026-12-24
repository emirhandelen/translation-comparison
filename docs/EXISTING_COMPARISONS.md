# Already-published comparison tables

No complete Google-vs-Hugging-Face table has been produced by this harness yet: the Google NMT
baseline has not been run (no API key), and the only local run so far is the NLLB smoke test.
This page collects the existing published tables that are closest to our question, so they can
serve as priors. They do **not** replace running the benchmark on your own models and data.

## 1. NLLB-200 paper (2022): Google Translate vs NLLB-200

**Source:** NLLB Team et al., *No Language Left Behind*, arXiv:2207.04672,
[Table 54](https://arxiv.org/abs/2207.04672) (Appendix E.2.2) and Table 34 (102 low-resource
directions, a subset of Table 54).

**Setup:** FLORES-200 devtest, 206 English-centric directions that overlap with the Google
Translate API (104 high-resource + 102 low-resource). Scores are **spBLEU / chrF++**.
`xx` = non-English language; `v.low` = very low-resource.

| Direction | System | All | High-resource | Low-resource | Very low-resource |
|---|---|---|---|---|---|
| English → xx | Google Translate | 37.5 / 54.3 | 42.5 / 58.3 | 32.3 / 50.3 | 27.0 / 46.5 |
| English → xx | NLLB-200 | 34.5 / 51.6 | 38.5 / 55.0 | 30.3 / 48.2 | 25.7 / 45.0 |
| xx → English | Google Translate | 39.0 / 59.9 | 42.2 / 62.5 | 35.9 / 57.1 | 35.8 / 57.0 |
| xx → English | NLLB-200 | 43.1 / 62.1 | 45.0 / 63.7 | 41.3 / 60.4 | 41.1 / 60.3 |
| Average | Google Translate | 38.3 / 57.1 | 42.3 / 60.4 | 34.1 / 53.7 | 31.3 / 51.7 |
| Average | NLLB-200 | 38.8 / 56.9 | 41.7 / 59.3 | 35.8 / 54.3 | 33.4 / 52.6 |

Table 34 (the 102 low-resource directions) reports the same low/very-low numbers:

| Direction | System | Low-resource | Very low-resource |
|---|---|---|---|
| English → xx | Google Translate | 32.3 / 50.3 | 27.0 / 46.5 |
| English → xx | NLLB-200 | 30.3 / 48.2 | 25.7 / 45.0 |
| xx → English | Google Translate | 35.9 / 57.1 | 35.8 / 57.0 |
| xx → English | NLLB-200 | 41.3 / 60.4 | 41.1 / 60.3 |
| Average | Google Translate | 34.1 / 53.7 | 31.3 / 51.7 |
| Average | NLLB-200 | 35.8 / 54.3 | 33.4 / 52.6 |

**What the authors say:** NLLB-200 is better on `xx → English` and on low/very-low-resource
directions; Google is better on `English → xx` (especially high-resource directions); overall
they are nearly tied on average. This matches our target direction (`X → English`), but the
table is aggregated over resource tiers, not broken down for Swahili, Arabic or Turkish.

**Caveats:**

- NLLB-200 here is the **54B-parameter MoE research model**, not the local distilled
  `nllb-200-distilled-600M` or `nllb-200-3.3B` checkpoints in our config.
- Google Translate is a 2022 snapshot of the commercial API.
- FLORES-200 is news/travel/Wikijunior text, not social media.

## 2. NLLB official per-language chrF++ (Hugging Face model cards)

**Sources:** official metrics CSVs linked from the NLLB model cards:

- 600M: <https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv>
- 3.3B: <https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_3b/metrics.csv>

**Metric:** chrF++ (FLORES-200 devtest). These CSVs contain **NLLB only**; they have no Google
Translate column. They are useful as the HF-side reference points for the local models.

| Direction | NLLB-200 distilled 600M | NLLB-200 3.3B |
|---|---:|---:|
| Swahili → English (`swh_Latn → eng_Latn`) | 60.7 | 65.0 |
| Arabic MSA → English (`arb_Arab → eng_Latn`) | 62.2 | 65.8 |
| Egyptian Arabic → English (`arz_Arab → eng_Latn`) | 55.6 | 58.6 |
| Moroccan Arabic → English (`ary_Arab → eng_Latn`) | 50.6 | 54.7 |
| Turkish → English (`tur_Latn → eng_Latn`) | 60.0 | 63.9 |
| English → Swahili (`eng_Latn → swh_Latn`) | 58.0 | 60.0 |
| English → Arabic MSA (`eng_Latn → arb_Arab`) | 51.4 | 55.0 |
| English → Turkish (`eng_Latn → tur_Latn`) | 52.9 | 57.8 |

**Caveats:** same FLORES-200 news/travel domain; no Google numbers; not a social-media test.

## 3. Zhu et al. (2023/2024): Google Translate vs NLLB-1.3B vs LLMs, per language

**Source:** Wenhao Zhu et al., *Multilingual Machine Translation with Large Language Models:
Empirical Results and Analysis*, arXiv:2304.04675, Table 7 (BLEU) and Table 8 (COMET).

**Setup:** FLORES-101, **first 100 sentences** per direction. Google Translate via
`translate.google.com` (2023); NLLB-1.3B (distilled); ChatGPT = GPT-3.5-turbo-0301;
GPT-4 = GPT-4-0613. BLEU is SentencePiece BLEU (spBLEU); COMET is `wmt22-comet-da`.

### Swahili, Arabic, Turkish → English

| Direction | Metric | Google Translate | NLLB-1.3B | GPT-4 | ChatGPT |
|---|---|---:|---:|---:|---:|
| Swahili → English (`swh`) | spBLEU | **56.98** | 47.58 | 53.27 | 49.29 |
| Arabic → English (`ara`) | spBLEU | **46.87** | 42.05 | 43.29 | 38.94 |
| Turkish → English (`tur`) | spBLEU | **43.49** | 39.42 | 43.43 | 38.14 |
| Swahili → English (`swh`) | COMET | 88.16 | 86.24 | **88.25** | 87.71 |
| Arabic → English (`ara`) | COMET | 88.06 | 87.38 | **88.10** | 87.74 |
| Turkish → English (`tur`) | COMET | 89.91 | 88.90 | **90.33** | 89.85 |

### English → Swahili, Arabic, Turkish

| Direction | Metric | Google Translate | NLLB-1.3B | GPT-4 | ChatGPT |
|---|---|---:|---:|---:|---:|
| English → Swahili (`swh`) | spBLEU | **48.25** | 40.43 | 44.01 | 37.19 |
| English → Arabic (`ara`) | spBLEU | **45.89** | 37.81 | 36.91 | 32.64 |
| English → Turkish (`tur`) | spBLEU | **44.29** | 35.58 | 37.05 | 35.05 |
| English → Swahili (`swh`) | COMET | 85.74 | 85.65 | **86.04** | 85.51 |
| English → Arabic (`ara`) | COMET | **87.92** | 86.73 | 87.05 | 86.80 |
| English → Turkish (`tur`) | COMET | **90.40** | 88.81 | 89.53 | 88.64 |

**What this table says:** in these 2023 measurements Google leads on spBLEU in all six
directions; on COMET the gaps are small and GPT-4 slightly edges Google on several `X → English`
directions (Swahili, Arabic, Turkish) and on English → Swahili.

**Caveats:**

- spBLEU is not directly comparable to the corpus chrF++ / whitespace-tokenized BLEU our harness
  reports, and this table has no confidence intervals.
- Only the first 100 FLORES-101 sentences per direction; FLORES-101 does not include the
  FLORES-200 additions, and it is still news text, not social media.
- Google Translate was accessed through the consumer web interface in 2023, not the Cloud
  Translation API; NLLB-1.3B is not the 600M or 3.3B checkpoint; GPT-4/ChatGPT are 2023 models.
- Not a substitute for testing your own local models on your own consumer posts/comments.

## 4. What is still missing (and what our harness adds)

None of the published tables gives a like-for-like comparison of:

- **Google Cloud Translation NMT** vs **local Hugging Face NLLB-600M / 3.3B / SeamlessM4T-v2 /
  Qwen3/Gemma**,
- on the **same segments**, with the **same metric implementation**, paired confidence intervals,
  entity/script diagnostics, latency, and cost,
- for **Swahili, Arabic (MSA + dialects), Turkish → English** on **social/consumer text**.

That is exactly what `mtbench run` produces once `GOOGLE_TRANSLATE_API_KEY` is set and a GPU is
available. The existing tables above give the expectation to test: Google is a strong baseline
on `X → English`, NLLB-200 3.3B is close to or better than NLLB-600M on FLORES, and social-media
behavior (hashtags, mentions, emojis, omissions, intent) is not captured by any of them.
