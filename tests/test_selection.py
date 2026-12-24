import csv
import json
from pathlib import Path

import pytest

from mtbench.config import clone_config, load_config
from mtbench.metrics import evaluate_run
from mtbench.report import write_outputs
from mtbench.selection import (
    render_selection_markdown,
    select_best_per_pair,
    selection_csv_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def row(provider, model, row_id, source_lang, source, reference, hypothesis, latency_ms=100.0):
    return {
        "cache_key": f"{provider}-{row_id}",
        "provider": provider,
        "provider_type": "test",
        "model": model,
        "id": row_id,
        "source_lang": source_lang,
        "target_lang": "en",
        "source_text": source,
        "reference": reference,
        "domain": "tweet",
        "topic": None,
        "intent": None,
        "metadata": {},
        "hypothesis": hypothesis,
        "error": None,
        "cached": False,
        "latency_ms": latency_ms,
        "input_chars": len(source),
        "output_chars": len(hypothesis),
        "input_tokens": None,
        "output_tokens": None,
        "extra": {},
        "timestamp": "2026-01-01T00:00:00+00:00",
    }


@pytest.fixture
def config():
    cfg = clone_config(load_config(ROOT / "configs" / "per_language.yaml"))
    cfg["report"]["bootstrap_samples"] = 100
    cfg["providers"]["hy_mt3_7b"] = {"type": "openai_compatible", "enabled": False, "model": "Hy-MT3-7B"}
    cfg["providers"]["index_translate_9b"] = {"type": "openai_compatible", "enabled": False, "model": "Index-Translate-9B"}
    cfg["providers"]["opus_mt_ar_en"] = {"type": "hf_seq2seq_local", "enabled": False, "model_id": "OPUS-MT-ar-en"}
    cfg["providers"]["opus_mt_tr_en"] = {"type": "hf_seq2seq_local", "enabled": False, "model_id": "OPUS-MT-tr-en"}
    return cfg


def sample_raw():
    google = [
        row("google_nmt", "nmt", "sw1", "sw", "Napenda bidhaa hii", "I love this product", "I like this product"),
        row("google_nmt", "nmt", "sw2", "sw", "Bei ni ghali sana", "The price is too high", "The price is high"),
        row("google_nmt", "nmt", "ar1", "ar", "أريد شراء هذا", "I want to buy this", "I want this"),
        row("google_nmt", "nmt", "ar2", "ar", "هذا ممتاز", "This is excellent", "This is very good"),
        row("google_nmt", "nmt", "tr1", "tr", "Ürün harika", "The product is great", "The product is good"),
        row("google_nmt", "nmt", "tr2", "tr", "Kargo çok hızlı", "Shipping is very fast", "Shipping is fast"),
    ]
    hy = [
        row("hy_mt3_7b", "Hy-MT3-7B", "sw1", "sw", "Napenda bidhaa hii", "I love this product", "I love this product"),
        row("hy_mt3_7b", "Hy-MT3-7B", "sw2", "sw", "Bei ni ghali sana", "The price is too high", "The price is too high"),
        row("hy_mt3_7b", "Hy-MT3-7B", "ar1", "ar", "أريد شراء هذا", "I want to buy this", "I need to buy this"),
        row("hy_mt3_7b", "Hy-MT3-7B", "ar2", "ar", "هذا ممتاز", "This is excellent", "This is good"),
        row("hy_mt3_7b", "Hy-MT3-7B", "tr1", "tr", "Ürün harika", "The product is great", "The product is great"),
        row("hy_mt3_7b", "Hy-MT3-7B", "tr2", "tr", "Kargo çok hızlı", "Shipping is very fast", "Shipping is fast"),
    ]
    index = [
        row("index_translate_9b", "Index-Translate-9B", "sw1", "sw", "Napenda bidhaa hii", "I love this product", "I love this product"),
        row("index_translate_9b", "Index-Translate-9B", "sw2", "sw", "Bei ni ghali sana", "The price is too high", "The price is high"),
        row("index_translate_9b", "Index-Translate-9B", "ar1", "ar", "أريد شراء هذا", "I want to buy this", "I want to buy this"),
        row("index_translate_9b", "Index-Translate-9B", "ar2", "ar", "هذا ممتاز", "This is excellent", "This is excellent"),
        row("index_translate_9b", "Index-Translate-9B", "tr1", "tr", "Ürün harika", "The product is great", "The product is good"),
        row("index_translate_9b", "Index-Translate-9B", "tr2", "tr", "Kargo çok hızlı", "Shipping is very fast", "Shipping is fast"),
    ]
    opus_ar = [
        row("opus_mt_ar_en", "OPUS-MT-ar-en", "ar1", "ar", "أريد شراء هذا", "I want to buy this", "I want to buy this"),
        row("opus_mt_ar_en", "OPUS-MT-ar-en", "ar2", "ar", "هذا ممتاز", "This is excellent", "This is good"),
    ]
    opus_tr = [
        row("opus_mt_tr_en", "OPUS-MT-tr-en", "tr1", "tr", "Ürün harika", "The product is great", "The product is great"),
        row("opus_mt_tr_en", "OPUS-MT-tr-en", "tr2", "tr", "Kargo çok hızlı", "Shipping is very fast", "Shipping is very fast"),
    ]
    return {
        "google_nmt": google,
        "hy_mt3_7b": hy,
        "index_translate_9b": index,
        "opus_mt_ar_en": opus_ar,
        "opus_mt_tr_en": opus_tr,
    }


def test_select_best_per_pair_picks_different_models(config):
    raw = sample_raw()
    result = select_best_per_pair(raw, config, metric="chrf", min_segments=2)
    selected = {item["pair"]: item for item in result["selected"]}
    assert set(selected) == {"ar->en", "sw->en", "tr->en"}
    assert selected["sw->en"]["best_provider"] == "hy_mt3_7b"
    assert selected["sw->en"]["best_model"] == "Hy-MT3-7B"
    assert selected["ar->en"]["best_provider"] == "index_translate_9b"
    assert selected["tr->en"]["best_provider"] == "opus_mt_tr_en"
    assert selected["ar->en"]["delta"] > 0
    assert selected["ar->en"]["baseline_provider"] == "google_nmt"
    assert selected["ar->en"]["baseline_model"] == "nmt"

    # Candidate leaderboards contain only providers that ran on the pair.
    assert {e["provider"] for e in result["leaderboards"]["ar->en"]} == {
        "hy_mt3_7b",
        "index_translate_9b",
        "opus_mt_ar_en",
    }
    assert {e["provider"] for e in result["leaderboards"]["sw->en"]} == {
        "hy_mt3_7b",
        "index_translate_9b",
    }
    assert result["leaderboards"]["ar->en"][0]["provider"] == "index_translate_9b"

    combined = result["combined_raw"]
    assert set(combined) == {"google_nmt", "open_weight_best"}
    assert len(combined["google_nmt"]) == 6
    assert len(combined["open_weight_best"]) == 6
    by_pair = {}
    for r in combined["open_weight_best"]:
        by_pair.setdefault(f"{r['source_lang']}->{r['target_lang']}", set()).add(r["model"])
    assert by_pair["sw->en"] == {"Hy-MT3-7B"}
    assert by_pair["ar->en"] == {"Index-Translate-9B"}
    assert by_pair["tr->en"] == {"OPUS-MT-tr-en"}
    assert all(r["selected_from"] for r in combined["open_weight_best"])


def test_select_best_combined_report_and_outputs(config, tmp_path):
    result = select_best_per_pair(sample_raw(), config, metric="chrf", min_segments=2)
    report = evaluate_run("unit_best", result["combined_raw"], result["combined_config"])
    assert report["baseline"] == "google_nmt"
    best = report["providers"]["open_weight_best"]
    assert best["pairs"]["sw->en"]["model"] == "Hy-MT3-7B"
    assert best["pairs"]["ar->en"]["model"] == "Index-Translate-9B"
    assert best["pairs"]["tr->en"]["model"] == "OPUS-MT-tr-en"
    assert report["comparisons"]["open_weight_best"]["sw->en"]["chrf"]["delta"] > 0
    assert report["comparisons"]["open_weight_best"]["ar->en"]["chrf"]["delta"] > 0

    paths = write_outputs(report, result["combined_raw"], tmp_path, result["combined_config"])
    with paths["summary_csv"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    best_rows = {r["pair"]: r for r in rows if r["provider"] == "open_weight_best"}
    assert best_rows["sw->en"]["model"] == "Hy-MT3-7B"
    assert best_rows["ar->en"]["model"] == "Index-Translate-9B"
    assert best_rows["tr->en"]["model"] == "OPUS-MT-tr-en"
    markdown = paths["report_md"].read_text(encoding="utf-8")
    assert "Index-Translate-9B" in markdown
    assert "OPUS-MT-tr-en" in markdown


def test_selection_markdown_and_csv(config):
    result = select_best_per_pair(sample_raw(), config, metric="chrf", min_segments=2)
    md = render_selection_markdown(result, run_name="unit")
    assert "Best open-weight model per language" in md
    assert "hy_mt3_7b" in md
    assert "index_translate_9b" in md
    assert "opus_mt_tr_en" in md
    rows = selection_csv_rows(result)
    assert len(rows) == 3
    assert {r["best_provider"] for r in rows} == {"hy_mt3_7b", "index_translate_9b", "opus_mt_tr_en"}


def test_min_segments_skips_small_candidates(config):
    raw = sample_raw()
    result = select_best_per_pair(raw, config, metric="chrf", min_segments=3)
    # Baseline pairs also have fewer than 3 rows, so nothing is evaluated.
    assert result["selected"] == []
    assert result["leaderboards"] == {}
    assert result["baselines"] == {}

    # With min_segments=2, a candidate with only one row on a pair is skipped.
    raw["hy_mt3_7b"] = [r for r in raw["hy_mt3_7b"] if r["id"] != "sw2"]
    result2 = select_best_per_pair(raw, config, metric="chrf", min_segments=2)
    assert "hy_mt3_7b" not in {e["provider"] for e in result2["leaderboards"]["sw->en"]}
    selected = {item["pair"]: item for item in result2["selected"]}
    assert selected["sw->en"]["best_provider"] == "index_translate_9b"


def test_no_references_reports_unselected(config):
    raw = sample_raw()
    for rows in raw.values():
        for r in rows:
            r["reference"] = None
    result = select_best_per_pair(raw, config, metric="chrf")
    assert result["selected"] == []
    assert len(result["unselected"]) == 3


def test_baseline_missing_raises(config):
    with pytest.raises(ValueError, match="Baseline"):
        select_best_per_pair({"hy_mt3_7b": sample_raw()["hy_mt3_7b"]}, config)
