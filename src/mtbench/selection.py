"""Select the best open-weight model per language pair and build a comparison.

The typical workflow is:
1. Run Google and several open-weight candidates into the same run directory.
2. Call `select_best_per_pair` to score every candidate per language pair and
   choose the winner.
3. Pass the returned `combined_raw` / `combined_config` to `evaluate_run` and
   `write_outputs` to get a report with providers `google_nmt` and
   `open_weight_best` (the latter using a different model per language).
"""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Iterable

from .config import clone_config, language_script
from .metrics import (
    CometScorer,
    compute_pair_metrics,
)

SUPPORTED_METRICS = ("chrf", "bleu", "comet")
ZERO_PRICING = {
    "price_in": 0.0,
    "price_out": 0.0,
    "free_chars": 0.0,
    "compute_per_hour": 0.0,
}


def _pair_key(row: dict[str, Any]) -> str:
    return f"{row.get('source_lang')}->{row.get('target_lang')}"


def _distinct_models(rows: list[dict[str, Any]], fallback: str = "") -> str:
    models = sorted({str(row["model"]) for row in rows if row.get("model")})
    return ", ".join(models) if models else fallback


def _group_by_pair(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_pair_key(row)].append(row)
    return dict(grouped)


def _metric_config(config: dict[str, Any], metric: str) -> dict[str, Any]:
    selected = clone_config(config)
    metrics_cfg = selected.setdefault("metrics", {})
    if metric == "chrf":
        metrics_cfg["compute_chrf"] = True
    elif metric == "bleu":
        metrics_cfg["compute_bleu"] = True
    elif metric == "comet":
        # The scorer is passed explicitly; keep the flag false so evaluate_run
        # does not load a second COMET model later unless the caller wants it.
        pass
    return selected


def _score_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    target_lang: str,
    comet_scorer: CometScorer | None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    target_script = language_script(config.get("languages", {}), target_lang)
    return compute_pair_metrics(
        rows,
        config,
        target_script=target_script,
        pricing=ZERO_PRICING,
        comet_scorer=comet_scorer,
    )


def select_best_per_pair(
    raw_by_provider: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
    *,
    baseline: str = "google_nmt",
    candidates: Iterable[str] | None = None,
    metric: str = "chrf",
    min_segments: int = 1,
    comet_scorer: CometScorer | None = None,
) -> dict[str, Any]:
    if baseline not in raw_by_provider:
        raise ValueError(f"Baseline provider {baseline!r} is not in raw results")
    metric = metric.lower()
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"metric must be one of {SUPPORTED_METRICS}, got {metric!r}")
    if metric == "comet" and comet_scorer is None:
        raise ValueError("metric='comet' requires a CometScorer instance")

    selection_config = _metric_config(config, metric)
    provider_names = list(raw_by_provider)
    if candidates is None:
        candidate_names = [name for name in provider_names if name != baseline]
    else:
        candidate_names = []
        for name in candidates:
            if name == baseline:
                continue
            if name not in raw_by_provider:
                raise ValueError(f"Candidate provider {name!r} is not in raw results")
            if name not in candidate_names:
                candidate_names.append(name)

    baseline_by_pair = _group_by_pair(raw_by_provider[baseline])
    candidate_by_pair: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: _group_by_pair(raw_by_provider[name]) for name in candidate_names
    }

    selected: list[dict[str, Any]] = []
    leaderboards: dict[str, list[dict[str, Any]]] = {}
    baselines: dict[str, dict[str, Any]] = {}
    unselected: list[dict[str, Any]] = []
    combined_baseline_rows: list[dict[str, Any]] = []
    combined_best_rows: list[dict[str, Any]] = []

    for pair in sorted(baseline_by_pair):
        baseline_rows = baseline_by_pair[pair]
        if len(baseline_rows) < min_segments:
            continue
        source_lang, target_lang = pair.split("->", 1)
        baseline_metrics, _ = _score_rows(
            baseline_rows, selection_config, target_lang, comet_scorer
        )
        baseline_score = baseline_metrics.get(metric)
        baseline_model = _distinct_models(
            baseline_rows,
            fallback=str(
                config.get("providers", {}).get(baseline, {}).get("model") or ""
            ),
        )
        baselines[pair] = {
            "provider": baseline,
            "model": baseline_model,
            "score": baseline_score,
            "chrf": baseline_metrics.get("chrf"),
            "bleu": baseline_metrics.get("bleu"),
            "comet": baseline_metrics.get("comet"),
            "failure_rate": baseline_metrics.get("failure_rate"),
            "latency_p50_ms": baseline_metrics.get("latency_p50_ms"),
            "n_segments": len(baseline_rows),
        }

        entries: list[dict[str, Any]] = []
        for name in candidate_names:
            rows = candidate_by_pair[name].get(pair, [])
            if len(rows) < min_segments:
                continue
            metrics, _ = _score_rows(rows, selection_config, target_lang, comet_scorer)
            score = metrics.get(metric)
            entries.append(
                {
                    "provider": name,
                    "model": _distinct_models(
                        rows,
                        fallback=str(
                            config.get("providers", {}).get(name, {}).get("model")
                            or config.get("providers", {}).get(name, {}).get("model_id")
                            or ""
                        ),
                    ),
                    "score": score,
                    "chrf": metrics.get("chrf"),
                    "bleu": metrics.get("bleu"),
                    "comet": metrics.get("comet"),
                    "failure_rate": metrics.get("failure_rate"),
                    "latency_p50_ms": metrics.get("latency_p50_ms"),
                    "n_segments": len(rows),
                }
            )

        entries.sort(
            key=lambda e: (
                e["score"] is not None,
                e["score"] if e["score"] is not None else float("-inf"),
                -(e["failure_rate"] if e["failure_rate"] is not None else 1.0),
                -(e["latency_p50_ms"] if e["latency_p50_ms"] is not None else float("inf")),
            ),
            reverse=True,
        )
        for rank, entry in enumerate(entries, start=1):
            entry["rank"] = rank
        leaderboards[pair] = entries

        valid_entries = [entry for entry in entries if entry["score"] is not None]
        if not valid_entries:
            unselected.append(
                {
                    "pair": pair,
                    "reason": "no candidate had a numeric score (missing references or metric disabled?)",
                }
            )
            continue
        best = valid_entries[0]

        selected.append(
            {
                "pair": pair,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "metric": metric,
                "n_segments": best["n_segments"],
                "baseline_provider": baseline,
                "baseline_model": baseline_model,
                "baseline_score": baseline_score,
                "best_provider": best["provider"],
                "best_model": best["model"],
                "best_score": best["score"],
                "delta": (
                    best["score"] - baseline_score
                    if baseline_score is not None and best["score"] is not None
                    else None
                ),
            }
        )
        for row in baseline_rows:
            copied = copy.deepcopy(row)
            copied["provider"] = baseline
            combined_baseline_rows.append(copied)
        for row in candidate_by_pair[best["provider"]][pair]:
            copied = copy.deepcopy(row)
            copied["provider"] = "open_weight_best"
            copied["selected_from"] = best["provider"]
            combined_best_rows.append(copied)

    combined_config = clone_config(selection_config)
    combined_config.setdefault("report", {})["baseline"] = baseline
    combined_config.setdefault("providers", {})["open_weight_best"] = {
        "type": "selected",
        "enabled": True,
        "model": "best open-weight model per language (see per-language table)",
        "price_usd_per_million_input_chars": 0.0,
        "price_usd_per_million_output_chars": 0.0,
        "free_chars_per_month": 0.0,
        "compute_usd_per_hour": 0.0,
    }
    combined_raw: dict[str, list[dict[str, Any]]] = {}
    if combined_baseline_rows:
        combined_raw[baseline] = combined_baseline_rows
    if combined_best_rows:
        combined_raw["open_weight_best"] = combined_best_rows

    return {
        "baseline": baseline,
        "metric": metric,
        "candidates": candidate_names,
        "selected": selected,
        "leaderboards": leaderboards,
        "baselines": baselines,
        "unselected": unselected,
        "combined_raw": combined_raw,
        "combined_config": combined_config,
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def _fmt_ms(value: Any) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"


def selection_csv_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in result["selected"]:
        rows.append(
            {
                "pair": item["pair"],
                "source_lang": item["source_lang"],
                "target_lang": item["target_lang"],
                "metric": item["metric"],
                "n_segments": item["n_segments"],
                "baseline_provider": item["baseline_provider"],
                "baseline_model": item["baseline_model"],
                "baseline_score": item["baseline_score"],
                "best_provider": item["best_provider"],
                "best_model": item["best_model"],
                "best_score": item["best_score"],
                "delta": item["delta"],
            }
        )
    return rows


def render_selection_markdown(result: dict[str, Any], run_name: str | None = None) -> str:
    metric = result["metric"]
    lines: list[str] = []
    title = "# Best open-weight model per language vs baseline"
    if run_name:
        title += f": `{run_name}`"
    lines.append(title)
    lines.append("")
    lines.append(
        f"Selection metric: `{metric}` (corpus-level; higher is better). "
        "Only providers that ran on a language pair are considered for that pair."
    )
    lines.append("")
    lines.append("## Selected comparison")
    lines.append("")
    if result["selected"]:
        lines.append(
            "| Pair | Segments | Baseline | Baseline model | Baseline score | Open-weight best | Best model | Best score | Δ |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for item in result["selected"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{item['pair']}`",
                        str(item["n_segments"]),
                        f"`{item['baseline_provider']}`",
                        str(item["baseline_model"]),
                        _fmt(item["baseline_score"]),
                        f"`{item['best_provider']}`",
                        str(item["best_model"]),
                        _fmt(item["best_score"]),
                        _fmt(item["delta"]),
                    ]
                )
                + " |"
            )
    else:
        lines.append("No language pair had a valid candidate score.")
    if result["unselected"]:
        lines.append("")
        lines.append("Pairs without a selection:")
        for item in result["unselected"]:
            lines.append(f"- `{item['pair']}`: {item['reason']}")
    lines.append("")
    lines.append("## Candidate leaderboards")
    for pair, entries in result["leaderboards"].items():
        lines.append("")
        lines.append(f"### `{pair}`")
        lines.append("")
        if not entries:
            lines.append("No candidates ran on this pair.")
            continue
        selected = next(
            (item for item in result["selected"] if item["pair"] == pair), None
        )
        lines.append("| Rank | Provider | Model | chrF++ | BLEU | COMET | Failures | p50 | Segments |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        baseline_entry = result.get("baselines", {}).get(pair)
        if baseline_entry:
            lines.append(
                "| baseline | "
                f"`{baseline_entry['provider']}` | {baseline_entry['model']} | "
                f"{_fmt(baseline_entry['chrf'])} | {_fmt(baseline_entry['bleu'])} | "
                f"{_fmt(baseline_entry['comet'])} | {_fmt_pct(baseline_entry['failure_rate'])} | "
                f"{_fmt_ms(baseline_entry['latency_p50_ms'])} | {baseline_entry['n_segments']} |"
            )
        for entry in entries:
            provider = f"`{entry['provider']}`"
            if selected and entry["provider"] == selected["best_provider"]:
                provider = f"**{provider}**"
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(entry["rank"]),
                        provider,
                        str(entry["model"]),
                        _fmt(entry["chrf"]),
                        _fmt(entry["bleu"]),
                        _fmt(entry["comet"]),
                        _fmt_pct(entry["failure_rate"]),
                        _fmt_ms(entry["latency_p50_ms"]),
                        str(entry["n_segments"]),
                    ]
                )
                + " |"
            )
    lines.append("")
    return "\n".join(lines)
