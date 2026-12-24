# Data

## Files

- `flores_pilot.jsonl` — 450 segments (150 each for Swahili, Arabic MSA and Turkish -> English),
  sampled deterministically from the FLORES-200 `devtest` split. This is a **general-domain
  sanity check** (Wikinews/Wikivoyage/Wikijunior style), **not social media**. It lets us test
  the harness and get a first quality signal before real data arrives.
- `flores_pilot.jsonl` is derived from FLORES-200, licensed CC BY-SA 4.0. See
  <https://github.com/facebookresearch/flores> for citation and license details.
- `social_smoke.jsonl` — 9 **synthetic, hand-written** social-style examples (Swahili, Arabic MSA,
  Egyptian/Moroccan Arabic, Turkish) for checking the pipeline and seeing how entity/intent fields
  work. The references are illustrative and **need native-speaker review**. Do not use this file
  to judge model quality or report benchmark numbers.

## JSONL schema

One JSON object per line:

```json
{
  "id": "post_000123",
  "source_lang": "sw",
  "target_lang": "en",
  "source_text": "Nimefurahi sana na huduma yenu, lakini bei ni ghali mno 😅",
  "reference": "I am very happy with your service, but the price is way too high 😅",
  "domain": "tweet",
  "topic": "pricing",
  "intent": "complaint",
  "metadata": {"country": "KE", "collected_at": "2026-01-10"}
}
```

Required fields:

| Field | Type | Notes |
|---|---|---|
| `id` | string | Unique across all loaded files. Keep it stable across systems. |
| `source_lang` | string | Canonical key from `configs/pilot.yaml` (`sw`, `ar`, `tr`, `ar-EG`, ...). Add new languages to the config first. |
| `target_lang` | string | Usually `en`. |
| `source_text` | string | The post/comment/tweet exactly as written (keep emojis, hashtags, mentions, typos). |

Optional fields:

| Field | Type | Notes |
|---|---|---|
| `reference` | string or null | Human English translation. Required for chrF/BLEU/COMET and paired comparisons. |
| `domain` | string | e.g. `tweet`, `comment`, `post`, `review`, `support_chat`. Defaults to `general`. |
| `topic` | string or null | Free-form topic for error analysis. |
| `intent` | string or null | Optional consumer-intent label (e.g. `complaint`, `purchase_intent`, `question`, `praise`). |
| `metadata` | object | Anything else you want to keep (country, source, timestamp, annotator, ...). |

## Collecting the social-media test set

For a useful comparison, aim for:

- **100–300 real segments per language**, stratified across domains (tweets, comments, posts,
  reviews, support chats) and lengths (short reactions, multi-sentence complaints).
- **Include the messy parts**: slang, typos, code-switching, emojis, hashtags, @mentions, URLs,
  numbers/prices, dialectal Arabic, romanized Arabic/Swahili, repeated characters.
- **Anonymize** usernames/emails/phone numbers, or replace them with consistent placeholders.
- **English references** written by fluent speakers, ideally native speakers of the source
  language. Keep references natural; do not "fix" the source meaning.
- **Do not use the same data to pick few-shot examples or fine-tune a model.** Keep a held-out
  set, and be aware that public benchmarks like FLORES may be in LLM training data.

If you have no references yet, the harness still runs and reports script/entity/latency/cost
diagnostics, but quality metrics and paired comparisons will be `n/a`. In that case, plan on a
blind native-speaker review or an LLM judge (not yet wired into this harness).

## Validate your file

```bash
.venv/bin/mtbench validate-data --config configs/pilot.yaml --data data/my_social_set.jsonl
```

Then add it to `data.paths` in a config (or pass `--data data/my_social_set.jsonl` to `run`).
