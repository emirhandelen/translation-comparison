"""Metrics, paired comparisons, and report data for a benchmark run."""

from __future__ import annotations

import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

import sacrebleu

from .checks import (
    identical_to_source,
    length_ratio,
    preservation_rates,
    script_ok,
)
from .config import language_script


# ---------------------------------------------------------------------------
# Small statistics helpers
# ---------------------------------------------------------------------------


def mean(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def percentile(values: Iterable[float], p: float) -> float | None:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    rank = (len(vals) - 1) * (p / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return vals[int(rank)]
    weight = rank - lower
    return vals[lower] + (vals[upper] - vals[lower]) * weight


def bootstrap_mean_ci(
    values: Iterable[float],
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 13,
) -> tuple[float | None, float | None]:
    vals = [float(v) for v in values if v is not None]
    if not vals or n_samples <= 0:
        return None, None
    if len(vals) == 1:
        return vals[0], vals[0]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_samples):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        means.append(total / n)
    alpha = (1.0 - confidence) / 2.0
    return percentile(means, alpha * 100.0), percentile(means, (1.0 - alpha) * 100.0)


# ---------------------------------------------------------------------------
# COMET (optional, lazy import)
# ---------------------------------------------------------------------------


class CometScorer:
    def __init__(self, model_name: str = "Unbabel/wmt22-comet-da", batch_size: int = 8, gpus: int = 0):
        try:
            from comet import download_model, load_from_checkpoint
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "COMET was enabled but 'unbabel-comet' is not installed. "
                "Install it with: pip install -e '.[comet]'"
            ) from exc
        model_path = download_model(model_name)
        self.model = load_from_checkpoint(model_path)
        self.batch_size = int(batch_size)
        self.gpus = int(gpus)

    def score(self, rows: list[dict[str, Any]]) -> tuple[list[float], float | None]:
        if not rows:
            return [], None
        data = [
            {"src": row["source_text"], "mt": row["hypothesis"], "ref": row["reference"]}
            for row in rows
        ]
        output = self.model.predict(data, batch_size=self.batch_size, gpus=self.gpus)
        if isinstance(output, dict):
            scores = [float(score) for score in output.get("scores", [])]
            system_score = output.get("system_score")
            if system_score is None and scores:
                system_score = sum(scores) / len(scores)
            return scores, (float(system_score) if system_score is not None else None)
        scores = [float(score) for score in output]
        return scores, (sum(scores) / len(scores) if scores else None)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _pricing(config: dict[str, Any], provider_name: str) -> dict[str, float]:
    spec = config.get("providers", {}).get(provider_name, {})
    return {
        "price_in": float(spec.get("price_usd_per_million_input_chars", 0.0) or 0.0),
        "price_out": float(spec.get("price_usd_per_million_output_chars", 0.0) or 0.0),
        "free_chars": float(spec.get("free_chars_per_month", 0.0) or 0.0),
        "compute_per_hour": float(spec.get("compute_usd_per_hour", 0.0) or 0.0),
    }


def _successful(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not row.get("error")]


def _non_empty(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if not row.get("error") and str(row.get("hypothesis") or "").strip()
    ]


def _with_reference(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in _non_empty(rows) if str(row.get("reference") or "").strip()
    ]


def compute_quality_metrics(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    comet_scorer: CometScorer | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    metrics_cfg = config.get("metrics", {})
    report_cfg = config.get("report", {})
    lowercase = bool(metrics_cfg.get("lowercase", True))
    compute_chrf = bool(metrics_cfg.get("compute_chrf", True))
    compute_bleu = bool(metrics_cfg.get("compute_bleu", True))

    result: dict[str, Any] = {
        "n_with_reference": 0,
        "chrf": None,
        "chrf_sent": None,
        "chrf_ci_low": None,
        "chrf_ci_high": None,
        "bleu": None,
        "comet": None,
    }
    segment_scores: dict[str, dict[str, float]] = {"chrf_sent": {}, "comet": {}}
    rows_with_ref = _with_reference(rows)
    result["n_with_reference"] = len(rows_with_ref)
    if not rows_with_ref:
        return result, segment_scores

    hypotheses = [str(row["hypothesis"]) for row in rows_with_ref]
    references = [[str(row["reference"]) for row in rows_with_ref]]

    if compute_chrf:
        chrf_metric = sacrebleu.CHRF(
            char_order=6,
            word_order=int(metrics_cfg.get("chrf_word_order", 2)),
            lowercase=lowercase,
        )
        result["chrf"] = float(chrf_metric.corpus_score(hypotheses, references).score)
        sentence_scores: list[float] = []
        for row in rows_with_ref:
            score = float(
                chrf_metric.sentence_score(
                    str(row["hypothesis"]), [str(row["reference"])]
                ).score
            )
            sentence_scores.append(score)
            segment_scores["chrf_sent"][str(row["id"])] = score
        result["chrf_sent"] = mean(sentence_scores)
        low, high = bootstrap_mean_ci(
            sentence_scores,
            n_samples=int(report_cfg.get("bootstrap_samples", 1000)),
            confidence=float(report_cfg.get("confidence", 0.95)),
            seed=int(report_cfg.get("seed", 13)),
        )
        result["chrf_ci_low"] = low
        result["chrf_ci_high"] = high

    if compute_bleu:
        bleu_metric = sacrebleu.BLEU(
            tokenize=str(metrics_cfg.get("bleu_tokenize", "none")),
            lowercase=lowercase,
        )
        result["bleu"] = float(bleu_metric.corpus_score(hypotheses, references).score)

    if comet_scorer is not None:
        scores, system_score = comet_scorer.score(rows_with_ref)
        if len(scores) != len(rows_with_ref):
            raise RuntimeError(
                f"COMET returned {len(scores)} scores for {len(rows_with_ref)} segments"
            )
        for row, score in zip(rows_with_ref, scores):
            segment_scores["comet"][str(row["id"])] = float(score)
        result["comet"] = (
            float(system_score) if system_score is not None else mean(scores)
        )

    return result, segment_scores


def compute_operational_metrics(
    rows: list[dict[str, Any]],
    pricing: dict[str, float],
    target_script: str | None = None,
) -> dict[str, Any]:
    n = len(rows)
    errors = sum(1 for row in rows if row.get("error"))
    successful = _successful(rows)
    empty = sum(
        1 for row in successful if not str(row.get("hypothesis") or "").strip()
    )
    non_empty = _non_empty(rows)
    failures = errors + empty

    timed_rows = [
        row
        for row in successful
        if isinstance(row.get("latency_ms"), (int, float))
    ]
    latencies = [float(row["latency_ms"]) for row in timed_rows]
    latency_sum_ms = sum(latencies)
    timed_input_chars = sum(
        int(row.get("input_chars") or len(str(row.get("source_text") or "")))
        for row in timed_rows
    )

    script_values: list[bool] = []
    identical_values: list[bool] = []
    preservation: dict[str, list[float]] = defaultdict(list)
    length_ratios: list[float] = []
    for row in non_empty:
        hypothesis = str(row.get("hypothesis") or "")
        source = str(row.get("source_text") or "")
        if target_script:
            value = script_ok(hypothesis, target_script)
            if value is not None:
                script_values.append(bool(value))
        identical_values.append(identical_to_source(source, hypothesis))
        for key, value in preservation_rates(source, hypothesis).items():
            if value is not None:
                preservation[key].append(float(value))
        reference = str(row.get("reference") or "").strip()
        if reference:
            ratio = length_ratio(hypothesis, reference)
            if ratio is not None:
                length_ratios.append(ratio)

    input_chars = sum(
        int(row.get("input_chars") or len(str(row.get("source_text") or "")))
        for row in successful
    )
    output_chars = sum(
        int(row.get("output_chars") or len(str(row.get("hypothesis") or "")))
        for row in successful
    )
    compute_hours = latency_sum_ms / 1000.0 / 3600.0
    compute_cost = compute_hours * pricing["compute_per_hour"]
    list_cost = (
        input_chars / 1_000_000.0 * pricing["price_in"]
        + output_chars / 1_000_000.0 * pricing["price_out"]
        + compute_cost
    )

    return {
        "n": n,
        "errors": errors,
        "empty": empty,
        "failure_rate": (failures / n) if n else None,
        "n_non_empty": len(non_empty),
        "script_ok_rate": mean(script_values),
        "identical_rate": mean(identical_values),
        "numbers_preservation": mean(preservation["numbers"]),
        "urls_preservation": mean(preservation["urls"]),
        "emails_preservation": mean(preservation["emails"]),
        "mentions_preservation": mean(preservation["mentions"]),
        "hashtags_preservation": mean(preservation["hashtags"]),
        "emojis_preservation": mean(preservation["emojis"]),
        "length_ratio": mean(length_ratios),
        "avg_input_chars": (input_chars / len(successful)) if successful else None,
        "avg_output_chars": (output_chars / len(non_empty)) if non_empty else None,
        "input_chars": input_chars,
        "output_chars": output_chars,
        "timed_n": len(latencies),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_mean_ms": mean(latencies),
        "chars_per_sec": (
            timed_input_chars / (latency_sum_ms / 1000.0)
            if latency_sum_ms > 0
            else None
        ),
        "compute_hours": compute_hours,
        "compute_cost_usd": compute_cost,
        "list_cost_usd": list_cost,
        "est_cost_usd": list_cost,
        "cost_per_million_chars_usd": (
            list_cost / input_chars * 1_000_000.0 if input_chars else None
        ),
        "free_chars_applied": 0.0,
    }


def _apply_free_allowance(
    metrics: dict[str, Any], free_chars: float, pricing: dict[str, float]
) -> None:
    input_chars = float(metrics.get("input_chars") or 0.0)
    output_chars = float(metrics.get("output_chars") or 0.0)
    applied = min(max(free_chars, 0.0), input_chars)
    est_cost = (
        max(0.0, input_chars - applied) / 1_000_000.0 * pricing["price_in"]
        + output_chars / 1_000_000.0 * pricing["price_out"]
        + float(metrics.get("compute_cost_usd") or 0.0)
    )
    metrics["free_chars_applied"] = applied
    metrics["est_cost_usd"] = est_cost
    metrics["cost_per_million_chars_usd"] = (
        est_cost / input_chars * 1_000_000.0 if input_chars else None
    )


def compute_pair_metrics(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    target_script: str | None = None,
    pricing: dict[str, float] | None = None,
    comet_scorer: CometScorer | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    pricing = pricing or {
        "price_in": 0.0,
        "price_out": 0.0,
        "free_chars": 0.0,
        "compute_per_hour": 0.0,
    }
    quality, segment_scores = compute_quality_metrics(rows, config, comet_scorer)
    operational = compute_operational_metrics(rows, pricing, target_script)
    return {**operational, **quality}, segment_scores


# ---------------------------------------------------------------------------
# Whole-run evaluation
# ---------------------------------------------------------------------------


def _provider_metadata(
    config: dict[str, Any], provider_name: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    spec = config.get("providers", {}).get(provider_name, {})
    first = rows[0] if rows else {}
    provider_type = spec.get("type") or first.get("provider_type") or "unknown"
    model = (
        spec.get("model_id")
        or spec.get("model")
        or first.get("model")
        or provider_type
    )
    return {
        "name": provider_name,
        "type": provider_type,
        "model": model,
    }


def _macro(metrics_list: list[dict[str, Any]], key: str) -> float | None:
    return mean(item.get(key) for item in metrics_list)


def _dataset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = Counter(f"{row.get('source_lang')}->{row.get('target_lang')}" for row in rows)
    domains = Counter(str(row.get("domain") or "general") for row in rows)
    sources = Counter(str(row.get("source_lang")) for row in rows)
    with_reference = sum(1 for row in rows if str(row.get("reference") or "").strip())
    return {
        "n_records": len(rows),
        "n_with_reference": with_reference,
        "pairs": dict(sorted(pairs.items())),
        "source_langs": dict(sorted(sources.items())),
        "domains": dict(sorted(domains.items())),
    }


def _pairwise_comparison(
    provider_scores: dict[str, float],
    baseline_scores: dict[str, float],
    config: dict[str, Any],
    metric_key: str,
) -> dict[str, Any] | None:
    report_cfg = config.get("report", {})
    ids = sorted(set(provider_scores) & set(baseline_scores))
    if not ids:
        return None
    diffs = [provider_scores[i] - baseline_scores[i] for i in ids]
    low, high = bootstrap_mean_ci(
        diffs,
        n_samples=int(report_cfg.get("bootstrap_samples", 1000)),
        confidence=float(report_cfg.get("confidence", 0.95)),
        seed=int(report_cfg.get("seed", 13)),
    )
    significant = low is not None and high is not None and (low > 0.0 or high < 0.0)
    return {
        "n_paired": len(ids),
        "delta": mean(diffs),
        "ci_low": low,
        "ci_high": high,
        "significant": bool(significant),
        "provider_wins_pct": mean(1.0 if d > 1e-9 else 0.0 for d in diffs),
        "baseline_wins_pct": mean(1.0 if d < -1e-9 else 0.0 for d in diffs),
        "ties_pct": mean(1.0 if abs(d) <= 1e-9 else 0.0 for d in diffs),
        "metric": metric_key,
    }


def evaluate_run(
    run_name: str,
    raw_by_provider: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
    comet_scorer: CometScorer | None = None,
) -> dict[str, Any]:
    if not raw_by_provider:
        raise ValueError("No raw results to evaluate")
    metrics_cfg = config.get("metrics", {})
    report_cfg = config.get("report", {})
    languages = config.get("languages", {})

    if comet_scorer is None and metrics_cfg.get("compute_comet", False):
        try:
            comet_scorer = CometScorer(
                model_name=str(metrics_cfg.get("comet_model", "Unbabel/wmt22-comet-da")),
                batch_size=int(metrics_cfg.get("comet_batch_size", 8)),
                gpus=int(metrics_cfg.get("comet_gpus", 0)),
            )
        except Exception as exc:  # noqa: BLE001 - keep the rest of the report usable
            print(f"[mtbench] warning: COMET disabled: {exc}", file=sys.stderr)

    provider_names = list(raw_by_provider)
    baseline = str(report_cfg.get("baseline") or provider_names[0])
    if baseline not in raw_by_provider:
        baseline = provider_names[0]

    providers_report: dict[str, Any] = {}
    all_segment_scores: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    first_rows = raw_by_provider[provider_names[0]]

    for provider_name, rows in raw_by_provider.items():
        pricing = _pricing(config, provider_name)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[f"{row.get('source_lang')}->{row.get('target_lang')}"].append(row)

        pairs_metrics: dict[str, Any] = {}
        pair_segment_scores: dict[str, Any] = {}
        for pair in sorted(grouped):
            pair_rows = grouped[pair]
            source_lang = str(pair_rows[0].get("source_lang"))
            target_lang = str(pair_rows[0].get("target_lang"))
            target_script = language_script(languages, target_lang)
            pair_metrics, segment_scores = compute_pair_metrics(
                pair_rows,
                config,
                target_script=target_script,
                pricing=pricing,
                comet_scorer=comet_scorer,
            )
            pair_models = sorted(
                {str(row["model"]) for row in pair_rows if row.get("model")}
            )
            if pair_models:
                pair_metrics["model"] = ", ".join(pair_models)
            pairs_metrics[pair] = pair_metrics
            pair_segment_scores[pair] = segment_scores

        # Pooled operational metrics, macro quality/diagnostic metrics.
        pooled = compute_operational_metrics(rows, pricing, target_script=None)
        pair_values = list(pairs_metrics.values())
        overall = dict(pooled)
        overall["n_pairs"] = len(pairs_metrics)
        overall["n_with_reference"] = sum(
            int(m.get("n_with_reference") or 0) for m in pair_values
        )
        for key in (
            "chrf",
            "chrf_sent",
            "bleu",
            "comet",
            "length_ratio",
            "script_ok_rate",
            "identical_rate",
            "numbers_preservation",
            "urls_preservation",
            "emails_preservation",
            "mentions_preservation",
            "hashtags_preservation",
            "emojis_preservation",
        ):
            overall[key] = _macro(pair_values, key)
        overall["chrf_ci_low"] = None
        overall["chrf_ci_high"] = None

        # Allocate the monthly free allowance across pairs proportionally to
        # input characters so that per-pair net costs sum to the overall net.
        total_input_chars = float(overall.get("input_chars") or 0.0)
        for pair_metrics in pair_values:
            pair_input = float(pair_metrics.get("input_chars") or 0.0)
            share = (
                pricing["free_chars"] * (pair_input / total_input_chars)
                if total_input_chars > 0
                else 0.0
            )
            _apply_free_allowance(pair_metrics, share, pricing)
        _apply_free_allowance(overall, pricing["free_chars"], pricing)

        meta = _provider_metadata(config, provider_name, rows)
        providers_report[provider_name] = {
            **meta,
            "pricing": pricing,
            "overall": overall,
            "pairs": pairs_metrics,
        }
        all_segment_scores[provider_name] = pair_segment_scores

    comparisons: dict[str, dict[str, Any]] = {}
    for provider_name in provider_names:
        if provider_name == baseline:
            continue
        comparisons[provider_name] = {}
        for pair, pair_metrics in providers_report[provider_name]["pairs"].items():
            baseline_pair = providers_report[baseline]["pairs"].get(pair)
            if not baseline_pair:
                continue
            entry: dict[str, Any] = {
                "corpus_delta_chrf": (
                    pair_metrics["chrf"] - baseline_pair["chrf"]
                    if pair_metrics.get("chrf") is not None
                    and baseline_pair.get("chrf") is not None
                    else None
                ),
                "corpus_delta_bleu": (
                    pair_metrics["bleu"] - baseline_pair["bleu"]
                    if pair_metrics.get("bleu") is not None
                    and baseline_pair.get("bleu") is not None
                    else None
                ),
            }
            chrf_cmp = _pairwise_comparison(
                all_segment_scores[provider_name][pair]["chrf_sent"],
                all_segment_scores[baseline][pair]["chrf_sent"],
                config,
                "sentence_chrf",
            )
            if chrf_cmp:
                entry["chrf"] = chrf_cmp
            comet_cmp = _pairwise_comparison(
                all_segment_scores[provider_name][pair]["comet"],
                all_segment_scores[baseline][pair]["comet"],
                config,
                "comet",
            )
            if comet_cmp:
                entry["comet"] = comet_cmp
            if entry.get("chrf") or entry.get("comet"):
                comparisons[provider_name][pair] = entry

    return {
        "run_name": run_name,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline": baseline,
        "providers": providers_report,
        "comparisons": comparisons,
        "dataset": _dataset_summary(first_rows),
    }
