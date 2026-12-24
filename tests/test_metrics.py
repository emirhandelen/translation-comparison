import csv
import json
from pathlib import Path

import pytest

from mtbench.config import clone_config, load_config
from mtbench.metrics import (
    bootstrap_mean_ci,
    evaluate_run,
    percentile,
)
from mtbench.report import write_outputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    cfg = load_config(ROOT / "configs" / "pilot.yaml")
    cfg = clone_config(cfg)
    cfg["report"]["bootstrap_samples"] = 200
    cfg["providers"]["google_nmt"]["free_chars_per_month"] = 50
    cfg["providers"]["nllb_600m"]["compute_usd_per_hour"] = 1.0
    return cfg


def make_row(provider, row_id, source_lang, source, reference, hypothesis, *, latency_ms=100.0, cached=False, error=None):
    return {
        "cache_key": f"{provider}-{row_id}",
        "provider": provider,
        "provider_type": "google_nmt" if provider == "google_nmt" else "nllb_local",
        "model": "nmt" if provider == "google_nmt" else "facebook/nllb-200-distilled-600M",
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
        "error": error,
        "cached": cached,
        "latency_ms": latency_ms,
        "input_chars": len(source),
        "output_chars": len(hypothesis),
        "input_tokens": None,
        "output_tokens": None,
        "extra": {},
        "timestamp": "2026-01-01T00:00:00+00:00",
    }


def sample_raw():
    google = [
        make_row("google_nmt", "sw1", "sw", "Napenda bidhaa hii", "I love this product", "I love this product", latency_ms=50.0),
        make_row("google_nmt", "sw2", "sw", "Bei 4,500 ni ghali sana", "The price 4,500 is too high", "The price 4,500 is too high", latency_ms=70.0),
        make_row("google_nmt", "ar1", "ar", "أريد شراء هذا", "I want to buy this", "I want to buy this", latency_ms=60.0),
        make_row("google_nmt", "ar2", "ar", "هذا ممتاز", "This is excellent", "This is excellent", latency_ms=80.0),
    ]
    nllb = [
        make_row("nllb_600m", "sw1", "sw", "Napenda bidhaa hii", "I love this product", "I love this product", latency_ms=200.0),
        make_row("nllb_600m", "sw2", "sw", "Bei 4,500 ni ghali sana", "The price 4,500 is too high", "The price is high", latency_ms=250.0),
        make_row("nllb_600m", "sw3", "sw", "Habari", "Hello", "", latency_ms=300.0, error="ProviderError: boom"),
        make_row("nllb_600m", "ar1", "ar", "أريد شراء هذا", "I want to buy this", "I want to buy this", latency_ms=220.0),
        make_row("nllb_600m", "ar2", "ar", "هذا ممتاز", "This is excellent", "This is excellent", cached=True, latency_ms=None),
    ]
    return {"google_nmt": google, "nllb_600m": nllb}


def test_percentile_and_bootstrap():
    assert percentile([], 50) is None
    assert percentile([5.0], 50) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    low, high = bootstrap_mean_ci([10.0] * 10, n_samples=50, seed=1)
    assert low == high == 10.0
    low, high = bootstrap_mean_ci([0.0, 10.0], n_samples=200, seed=1)
    assert low is not None and high is not None and low <= high


def test_evaluate_run_metrics_cost_and_comparisons(config):
    raw = sample_raw()
    report = evaluate_run("unit", raw, config)

    assert report["baseline"] == "google_nmt"
    assert report["dataset"]["n_records"] == 4
    assert report["dataset"]["pairs"] == {"ar->en": 2, "sw->en": 2}
    google = report["providers"]["google_nmt"]["overall"]
    nllb = report["providers"]["nllb_600m"]["overall"]

    # Quality is computed; NLLB has one failed segment.
    assert google["n"] == 4 and google["errors"] == 0
    assert nllb["n"] == 5 and nllb["errors"] == 1
    assert nllb["failure_rate"] == pytest.approx(0.2)
    assert google["chrf"] == pytest.approx(100.0)
    assert nllb["chrf"] < 100.0
    # CIs are reported per pair; the overall row is a macro average.
    assert google["chrf_ci_low"] is None
    assert report["providers"]["google_nmt"]["pairs"]["sw->en"]["chrf_ci_low"] == pytest.approx(100.0)
    sw_nllb_ci = report["providers"]["nllb_600m"]["pairs"]["sw->en"]
    assert sw_nllb_ci["chrf_ci_low"] is not None and sw_nllb_ci["chrf_ci_high"] is not None
    assert google["bleu"] == pytest.approx(100.0)
    assert google["comet"] is None

    # Latency excludes cached and failed rows.
    assert nllb["timed_n"] == 3
    assert nllb["latency_p50_ms"] == pytest.approx(220.0)
    assert google["timed_n"] == 4
    assert google["latency_p50_ms"] == pytest.approx(65.0)
    assert nllb["compute_cost_usd"] > 0

    # Entity preservation: Google keeps 4,500; NLLB drops it.
    sw_google = report["providers"]["google_nmt"]["pairs"]["sw->en"]
    sw_nllb = report["providers"]["nllb_600m"]["pairs"]["sw->en"]
    assert sw_google["numbers_preservation"] == 1.0
    assert sw_nllb["numbers_preservation"] == 0.0
    assert sw_google["script_ok_rate"] == 1.0
    assert sw_google["identical_rate"] == 0.0
    # Arabic source -> English target should be Latin script.
    assert report["providers"]["google_nmt"]["pairs"]["ar->en"]["script_ok_rate"] == 1.0

    # Free tier applied at run level and allocated proportionally across pairs.
    assert google["free_chars_applied"] == pytest.approx(50.0)
    assert google["list_cost_usd"] > google["est_cost_usd"] > 0
    pair_est_sum = sum(p["est_cost_usd"] for p in report["providers"]["google_nmt"]["pairs"].values())
    assert pair_est_sum == pytest.approx(google["est_cost_usd"], rel=1e-9)
    assert nllb["list_cost_usd"] == pytest.approx(nllb["est_cost_usd"])

    # Paired comparison uses common successful segments only.
    sw_cmp = report["comparisons"]["nllb_600m"]["sw->en"]
    assert sw_cmp["chrf"]["n_paired"] == 2
    assert sw_cmp["chrf"]["delta"] < 0
    assert sw_cmp["chrf"]["baseline_wins_pct"] == pytest.approx(0.5)
    assert "significant" in sw_cmp["chrf"]
    assert sw_cmp["corpus_delta_chrf"] < 0
    ar_cmp = report["comparisons"]["nllb_600m"]["ar->en"]
    assert ar_cmp["chrf"]["n_paired"] == 2
    assert ar_cmp["chrf"]["delta"] == pytest.approx(0.0)


def test_evaluate_run_without_google_uses_first_provider_as_baseline(config):
    raw = {"nllb_600m": sample_raw()["nllb_600m"]}
    report = evaluate_run("unit", raw, config)
    assert report["baseline"] == "nllb_600m"
    assert report["comparisons"] == {}


def test_evaluate_run_with_no_references(config):
    rows = sample_raw()["google_nmt"]
    for row in rows:
        row["reference"] = None
    report = evaluate_run("unit", {"google_nmt": rows}, config)
    overall = report["providers"]["google_nmt"]["overall"]
    assert overall["chrf"] is None
    assert overall["bleu"] is None
    assert overall["n_with_reference"] == 0
    assert overall["script_ok_rate"] == 1.0
    assert overall["latency_p50_ms"] is not None


def test_fake_comet_scorer(config):
    class FakeComet:
        def score(self, rows):
            return [0.8 for _ in rows], 0.8

    config["metrics"]["compute_comet"] = False
    raw = sample_raw()
    # Monkeypatch the scorer constructor path by injecting through evaluate_run's
    # COMET branch is awkward; test compute_quality_metrics directly instead.
    from mtbench.metrics import compute_quality_metrics

    metrics, segments = compute_quality_metrics(raw["google_nmt"], config, FakeComet())
    assert metrics["comet"] == pytest.approx(0.8)
    assert set(segments["comet"]) == {"sw1", "sw2", "ar1", "ar2"}
    assert segments["chrf_sent"]["sw1"] == pytest.approx(100.0)


def test_write_outputs(config, tmp_path):
    raw = sample_raw()
    report = evaluate_run("unit", raw, config)
    paths = write_outputs(report, raw, tmp_path, config)
    for key in ("summary_csv", "overall_csv", "predictions_csv", "failures_csv", "report_json", "report_md", "report_html"):
        assert paths[key].is_file(), key

    with paths["summary_csv"].open(encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 4
    assert {row["provider"] for row in summary} == {"google_nmt", "nllb_600m"}

    with paths["failures_csv"].open(encoding="utf-8") as handle:
        failures = list(csv.DictReader(handle))
    assert len(failures) == 1
    assert failures[0]["id"] == "sw3"

    with paths["predictions_csv"].open(encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 9
    nllb_sw1 = next(r for r in predictions if r["provider"] == "nllb_600m" and r["id"] == "sw1")
    assert float(nllb_sw1["chrf_sent"]) == pytest.approx(100.0)

    markdown = paths["report_md"].read_text(encoding="utf-8")
    assert "nllb_600m" in markdown
    assert "Paired comparison" in markdown
    assert "sw->en" in markdown
    html_text = paths["report_html"].read_text(encoding="utf-8")
    assert "<table>" in html_text
    assert "nllb_600m" in html_text
    data = json.loads(paths["report_json"].read_text(encoding="utf-8"))
    assert data["baseline"] == "google_nmt"
