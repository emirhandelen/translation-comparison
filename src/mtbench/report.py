"""Write CSV, Markdown, HTML, and JSON outputs for a benchmark run."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import sacrebleu

from .checks import identical_to_source, script_ok
from .config import language_script

SUMMARY_COLUMNS = [
    "provider",
    "provider_type",
    "model",
    "pair",
    "source_lang",
    "target_lang",
    "n",
    "errors",
    "empty",
    "failure_rate",
    "n_with_reference",
    "chrf",
    "chrf_sent",
    "chrf_ci_low",
    "chrf_ci_high",
    "bleu",
    "comet",
    "script_ok_rate",
    "identical_rate",
    "numbers_preservation",
    "urls_preservation",
    "emails_preservation",
    "mentions_preservation",
    "hashtags_preservation",
    "emojis_preservation",
    "length_ratio",
    "avg_input_chars",
    "avg_output_chars",
    "input_chars",
    "output_chars",
    "timed_n",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_mean_ms",
    "chars_per_sec",
    "compute_hours",
    "list_cost_usd",
    "est_cost_usd",
    "cost_per_million_chars_usd",
    "free_chars_applied",
]

OVERALL_COLUMNS = [
    "provider",
    "provider_type",
    "model",
    "n_pairs",
    "n",
    "errors",
    "empty",
    "failure_rate",
    "n_with_reference",
    "chrf",
    "chrf_sent",
    "bleu",
    "comet",
    "script_ok_rate",
    "identical_rate",
    "numbers_preservation",
    "urls_preservation",
    "emails_preservation",
    "mentions_preservation",
    "hashtags_preservation",
    "emojis_preservation",
    "length_ratio",
    "avg_input_chars",
    "avg_output_chars",
    "input_chars",
    "output_chars",
    "timed_n",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_mean_ms",
    "chars_per_sec",
    "compute_hours",
    "list_cost_usd",
    "est_cost_usd",
    "cost_per_million_chars_usd",
    "free_chars_applied",
]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100.0:.{digits}f}%"


def _ms(value: Any) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if value >= 1000.0:
        return f"{value / 1000.0:.2f} s"
    return f"{value:.0f} ms"


def _usd(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):,.{digits}f}"


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _escape_md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(_escape_md(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_md(cell) for cell in row) + " |")
    return "\n".join(lines)


def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
    parts = ["<table><thead><tr>"]
    parts.extend(f"<th>{html.escape(str(h))}</th>" for h in headers)
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        parts.extend(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _chrf_cell(metrics: dict[str, Any]) -> str:
    if metrics.get("chrf") is None:
        return "n/a"
    low, high = metrics.get("chrf_ci_low"), metrics.get("chrf_ci_high")
    if low is None or high is None:
        return _num(metrics["chrf"])
    return f"{_num(metrics['chrf'])} [{_num(low)}, {_num(high)}]"


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------


def _quality_overall_rows(report: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name, provider in report["providers"].items():
        m = provider["overall"]
        rows.append(
            [
                name,
                provider.get("type", ""),
                provider.get("model", ""),
                _int_or_none(m.get("n")),
                _pct(m.get("failure_rate")),
                _num(m.get("chrf")),
                _num(m.get("bleu")),
                _num(m.get("comet")),
                _pct(m.get("script_ok_rate")),
                _pct(m.get("identical_rate")),
                _pct(m.get("numbers_preservation")),
                _pct(m.get("mentions_preservation")),
                _pct(m.get("hashtags_preservation")),
                _pct(m.get("emojis_preservation")),
            ]
        )
    return rows


def _quality_overall_headers() -> list[str]:
    return [
        "System",
        "Type",
        "Model",
        "Segments",
        "Failure rate",
        "chrF++",
        "BLEU",
        "COMET",
        "Script OK",
        "Identical",
        "Numbers",
        "Mentions",
        "Hashtags",
        "Emojis",
    ]


def _ops_overall_rows(report: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name, provider in report["providers"].items():
        m = provider["overall"]
        rows.append(
            [
                name,
                _int_or_none(m.get("n")),
                _int_or_none(m.get("errors")),
                _int_or_none(m.get("empty")),
                _ms(m.get("latency_p50_ms")),
                _ms(m.get("latency_p95_ms")),
                _num(m.get("chars_per_sec"), 1),
                _int_or_none(m.get("input_chars")),
                _usd(m.get("list_cost_usd")),
                _usd(m.get("est_cost_usd")),
                _usd(m.get("cost_per_million_chars_usd"), 2),
                _int_or_none(m.get("free_chars_applied")),
            ]
        )
    return rows


def _ops_overall_headers() -> list[str]:
    return [
        "System",
        "Segments",
        "Errors",
        "Empty",
        "Latency p50",
        "Latency p95",
        "Input chars/s",
        "Input chars",
        "Gross cost",
        "Est. cost",
        "Cost / 1M chars",
        "Free chars applied",
    ]


def _pair_headers() -> list[str]:
    return [
        "System",
        "Model",
        "chrF++ [95% CI]",
        "BLEU",
        "COMET",
        "Script OK",
        "Identical",
        "Numbers",
        "Mentions",
        "Hashtags",
        "URLs",
        "Emojis",
        "Latency p50",
        "Latency p95",
        "Est. cost",
    ]


def _pair_rows(report: dict[str, Any], pair: str) -> list[list[Any]]:
    rows = []
    for name, provider in report["providers"].items():
        m = provider["pairs"].get(pair)
        if not m:
            continue
        rows.append(
            [
                name,
                m.get("model") or provider.get("model") or "",
                _chrf_cell(m),
                _num(m.get("bleu")),
                _num(m.get("comet")),
                _pct(m.get("script_ok_rate")),
                _pct(m.get("identical_rate")),
                _pct(m.get("numbers_preservation")),
                _pct(m.get("mentions_preservation")),
                _pct(m.get("hashtags_preservation")),
                _pct(m.get("urls_preservation")),
                _pct(m.get("emojis_preservation")),
                _ms(m.get("latency_p50_ms")),
                _ms(m.get("latency_p95_ms")),
                _usd(m.get("est_cost_usd")),
            ]
        )
    return rows


def _comparison_headers() -> list[str]:
    return [
        "System",
        "Pair",
        "n paired",
        "Δ corpus chrF++",
        "Δ sentence chrF++ [95% CI]",
        "Significant?",
        "System wins",
        "Baseline wins",
        "Δ COMET [95% CI]",
    ]


def _comparison_rows(report: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for provider_name, pairs in report.get("comparisons", {}).items():
        for pair, entry in sorted(pairs.items()):
            chrf = entry.get("chrf")
            comet = entry.get("comet")
            if chrf:
                delta_ci = f"{_num(chrf['delta'])} [{_num(chrf['ci_low'])}, {_num(chrf['ci_high'])}]"
                significant = "yes" if chrf["significant"] else "no"
                n_paired = _int_or_none(chrf.get("n_paired"))
                system_wins = _pct(chrf.get("provider_wins_pct"))
                baseline_wins = _pct(chrf.get("baseline_wins_pct"))
            else:
                delta_ci = "n/a"
                significant = "n/a"
                n_paired = None
                system_wins = "n/a"
                baseline_wins = "n/a"
            comet_cell = (
                f"{_num(comet['delta'])} [{_num(comet['ci_low'])}, {_num(comet['ci_high'])}]"
                if comet
                else "n/a"
            )
            rows.append(
                [
                    provider_name,
                    pair,
                    n_paired if n_paired is not None else "n/a",
                    _num(entry.get("corpus_delta_chrf")),
                    delta_ci,
                    significant,
                    system_wins,
                    baseline_wins,
                    comet_cell,
                ]
            )
    return rows


# ---------------------------------------------------------------------------
# Markdown / HTML
# ---------------------------------------------------------------------------


def _notes(report: dict[str, Any], config: dict[str, Any]) -> list[str]:
    metrics_cfg = config.get("metrics", {})
    report_cfg = config.get("report", {})
    notes = [
        "Quality scores use human references. `chrF++` is corpus-level sacrebleu chrF++; "
        "`[95% CI]` is a bootstrap confidence interval for the mean sentence chrF++ "
        f"({int(report_cfg.get('bootstrap_samples', 1000))} resamples).",
        "Paired comparisons use the same segments for both systems. `Significant?` is yes "
        "when the 95% bootstrap CI of the mean paired sentence-chrF++ difference excludes 0; "
        "it is a diagnostic, not a substitute for human review.",
        "Latency excludes cached results and failed calls, and is measured sequentially "
        "(one segment at a time). It is not batched throughput.",
        "Cost uses each provider's configured price per 1M input/output characters and its "
        "configured free monthly allowance, allocated proportionally across pairs (Google NMT: "
        "$20/1M input chars after 500k free chars/month). Local compute is $0 unless "
        "`compute_usd_per_hour` is set.",
        "`Identical` is the share of non-empty outputs identical to the source after "
        "case/punctuation normalization. It is a useful red flag for same-script pairs "
        "(Swahili/Turkish -> English) but not proof of an error.",
        "Entity rates (numbers, URLs, emails, mentions, hashtags, emojis) are presence checks. "
        "A number written as a word or a reformatted URL will be counted as missing.",
        "Automatic metrics are proxies. For consumer intent, inspect `predictions.csv` and "
        "have native speakers review a stratified sample, especially for slang, dialect and "
        "code-switched posts.",
        "Check model licenses before production: NLLB-200 and SeamlessM4T-v2 checkpoints are "
        "CC-BY-NC-4.0 (non-commercial); Google Cloud Translation is governed by Google Cloud terms.",
    ]
    if not metrics_cfg.get("compute_comet", False):
        notes.append(
            "COMET is disabled in this run. Enable `metrics.compute_comet` and install the "
            "`[comet]` extra to add it."
        )
    return notes


def _render_markdown(report: dict[str, Any], config: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# Translation benchmark: `{report['run_name']}`")
    lines.append("")
    lines.append(f"- Generated: {report['generated_at']}")
    lines.append(f"- Baseline for comparisons: `{report['baseline']}`")
    dataset = report.get("dataset", {})
    lines.append(
        f"- Dataset: {dataset.get('n_records', 0)} segments, "
        f"{dataset.get('n_with_reference', 0)} with references"
    )
    lines.append(
        "- Language pairs: "
        + (", ".join(f"`{pair}`" for pair in dataset.get("pairs", {})) or "n/a")
    )
    lines.append(
        "- Domains: "
        + (", ".join(f"`{k}` ({v})" for k, v in dataset.get("domains", {}).items()) or "n/a")
    )
    lines.append("")

    lines.append("## Overall quality and diagnostics (macro average across language pairs)")
    lines.append("")
    lines.append(
        _md_table(_quality_overall_headers(), _quality_overall_rows(report))
    )
    lines.append("")
    lines.append("## Overall operations and cost")
    lines.append("")
    lines.append(_md_table(_ops_overall_headers(), _ops_overall_rows(report)))
    lines.append("")

    lines.append("## Results by language pair")
    for pair, pair_meta in _pair_meta(report, config):
        lines.append("")
        lines.append(f"### `{pair}`")
        lines.append("")
        n_with_ref = pair_meta.get("n_with_reference")
        n_total = pair_meta.get("n")
        segment_word = "segment" if n_total == 1 else "segments"
        lines.append(
            f"{n_total} {segment_word}; {n_with_ref} with references. "
            "Quality columns are `n/a` when no references are available."
        )
        lines.append("")
        lines.append(_md_table(_pair_headers(), _pair_rows(report, pair)))
    lines.append("")

    lines.append(f"## Paired comparison vs `{report['baseline']}`")
    lines.append("")
    comparison_rows = _comparison_rows(report)
    if comparison_rows:
        lines.append(_md_table(_comparison_headers(), comparison_rows))
    else:
        lines.append("No paired comparisons available (need a second provider and references).")
    lines.append("")

    lines.append("## Notes and caveats")
    lines.append("")
    for note in _notes(report, config):
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `overall.csv` / `summary.csv` — machine-readable metrics")
    lines.append("- `predictions.csv` — every source, reference and hypothesis for review")
    lines.append("- `failures.csv` — errors and empty outputs")
    lines.append("- `report.json` — full metrics and comparisons as JSON")
    lines.append("")
    return "\n".join(lines)


def _pair_meta(report: dict[str, Any], config: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    pairs: set[str] = set()
    for provider in report["providers"].values():
        pairs.update(provider["pairs"])
    result = []
    for pair in sorted(pairs):
        meta: dict[str, Any] = {}
        for provider in report["providers"].values():
            if pair in provider["pairs"]:
                meta = provider["pairs"][pair]
                break
        result.append((pair, meta))
    return result


def _render_html(report: dict[str, Any], config: dict[str, Any]) -> str:
    def table(headers: list[str], rows: list[list[Any]]) -> str:
        return _html_table(headers, rows)

    parts: list[str] = []
    parts.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    parts.append(f"<title>Translation benchmark: {html.escape(report['run_name'])}</title>")
    parts.append(
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem;line-height:1.45;color:#1f2328}"
        "h1,h2,h3{line-height:1.2} table{border-collapse:collapse;width:100%;margin:0.75rem 0 1.5rem;font-size:0.88rem}"
        "th,td{border:1px solid #d0d7de;padding:0.4rem 0.55rem;text-align:left;vertical-align:top}"
        "th{background:#f6f8fa;position:sticky;top:0} tr:nth-child(even) td{background:#fbfcfd}"
        ".wrap{overflow-x:auto} code{background:#f6f8fa;padding:0.1rem 0.25rem;border-radius:4px}"
        "li{margin:0.3rem 0}"
        "</style></head><body>"
    )
    parts.append(f"<h1>Translation benchmark: <code>{html.escape(report['run_name'])}</code></h1>")
    dataset = report.get("dataset", {})
    parts.append(
        f"<p>Generated {html.escape(report['generated_at'])} · baseline "
        f"<code>{html.escape(report['baseline'])}</code> · "
        f"{dataset.get('n_records', 0)} segments, {dataset.get('n_with_reference', 0)} with references</p>"
    )
    parts.append("<h2>Overall quality and diagnostics (macro average)</h2><div class='wrap'>")
    parts.append(table(_quality_overall_headers(), _quality_overall_rows(report)))
    parts.append("</div><h2>Overall operations and cost</h2><div class='wrap'>")
    parts.append(table(_ops_overall_headers(), _ops_overall_rows(report)))
    parts.append("</div><h2>Results by language pair</h2>")
    for pair, meta in _pair_meta(report, config):
        n_total = meta.get("n")
        segment_word = "segment" if n_total == 1 else "segments"
        parts.append(
            f"<h3><code>{html.escape(pair)}</code></h3>"
            f"<p>{n_total} {segment_word}; {meta.get('n_with_reference')} with references.</p>"
            "<div class='wrap'>"
        )
        parts.append(table(_pair_headers(), _pair_rows(report, pair)))
        parts.append("</div>")
    parts.append(f"<h2>Paired comparison vs <code>{html.escape(report['baseline'])}</code></h2>")
    comparison_rows = _comparison_rows(report)
    if comparison_rows:
        parts.append("<div class='wrap'>")
        parts.append(table(_comparison_headers(), comparison_rows))
        parts.append("</div>")
    else:
        parts.append("<p>No paired comparisons available.</p>")
    parts.append("<h2>Notes and caveats</h2><ul>")
    for note in _notes(report, config):
        parts.append(f"<li>{html.escape(note)}</li>")
    parts.append("</ul></body></html>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# CSV / JSON writers
# ---------------------------------------------------------------------------


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def _summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, provider in report["providers"].items():
        for pair, metrics in provider["pairs"].items():
            source_lang, target_lang = pair.split("->", 1)
            rows.append(
                {
                    "provider": name,
                    "provider_type": provider.get("type"),
                    "model": metrics.get("model") or provider.get("model"),
                    "pair": pair,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    **metrics,
                }
            )
    return rows


def _overall_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, provider in report["providers"].items():
        rows.append(
            {
                "provider": name,
                "provider_type": provider.get("type"),
                "model": provider.get("model"),
                **provider["overall"],
            }
        )
    return rows


def _prediction_rows(
    raw_by_provider: dict[str, list[dict[str, Any]]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    metrics_cfg = config.get("metrics", {})
    languages = config.get("languages", {})
    compute_chrf = bool(metrics_cfg.get("compute_chrf", True))
    lowercase = bool(metrics_cfg.get("lowercase", True))
    chrf_metric = (
        sacrebleu.CHRF(
            char_order=6,
            word_order=int(metrics_cfg.get("chrf_word_order", 2)),
            lowercase=lowercase,
        )
        if compute_chrf
        else None
    )
    rows: list[dict[str, Any]] = []
    for provider_name, provider_rows in raw_by_provider.items():
        for row in provider_rows:
            hypothesis = str(row.get("hypothesis") or "")
            reference = str(row.get("reference") or "").strip()
            error = row.get("error")
            chrf_sent = None
            if chrf_metric is not None and not error and hypothesis.strip() and reference:
                chrf_sent = float(
                    chrf_metric.sentence_score(hypothesis, [reference]).score
                )
            target_script = language_script(languages, str(row.get("target_lang")))
            rows.append(
                {
                    "provider": provider_name,
                    "model": row.get("model"),
                    "id": row.get("id"),
                    "source_lang": row.get("source_lang"),
                    "target_lang": row.get("target_lang"),
                    "domain": row.get("domain"),
                    "source_text": row.get("source_text"),
                    "reference": row.get("reference"),
                    "hypothesis": hypothesis,
                    "error": error,
                    "cached": row.get("cached"),
                    "latency_ms": row.get("latency_ms"),
                    "input_chars": row.get("input_chars"),
                    "output_chars": row.get("output_chars"),
                    "chrf_sent": chrf_sent,
                    "identical_to_source": (
                        identical_to_source(str(row.get("source_text") or ""), hypothesis)
                        if hypothesis.strip() and not error
                        else None
                    ),
                    "script_ok": (
                        script_ok(hypothesis, target_script)
                        if hypothesis.strip() and not error
                        else None
                    ),
                }
            )
    rows.sort(
        key=lambda r: (
            str(r.get("provider")),
            str(r.get("source_lang")),
            str(r.get("target_lang")),
            str(r.get("id")),
        )
    )
    return rows


def _failure_rows(raw_by_provider: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for provider_name, provider_rows in raw_by_provider.items():
        for row in provider_rows:
            if row.get("error") or not str(row.get("hypothesis") or "").strip():
                rows.append(
                    {
                        "provider": provider_name,
                        "id": row.get("id"),
                        "source_lang": row.get("source_lang"),
                        "target_lang": row.get("target_lang"),
                        "source_text": row.get("source_text"),
                        "error": row.get("error") or "empty translation",
                        "latency_ms": row.get("latency_ms"),
                    }
                )
    return rows


def write_outputs(
    report: dict[str, Any],
    raw_by_provider: dict[str, list[dict[str, Any]]],
    out_dir: str | Path,
    config: dict[str, Any],
) -> dict[str, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary_path = out_path / "summary.csv"
    _write_csv(summary_path, SUMMARY_COLUMNS, _summary_rows(report))

    overall_path = out_path / "overall.csv"
    _write_csv(overall_path, OVERALL_COLUMNS, _overall_rows(report))

    predictions_path = out_path / "predictions.csv"
    prediction_rows = _prediction_rows(raw_by_provider, config)
    prediction_columns = [
        "provider",
        "model",
        "id",
        "source_lang",
        "target_lang",
        "domain",
        "source_text",
        "reference",
        "hypothesis",
        "error",
        "cached",
        "latency_ms",
        "input_chars",
        "output_chars",
        "chrf_sent",
        "identical_to_source",
        "script_ok",
    ]
    _write_csv(predictions_path, prediction_columns, prediction_rows)

    failures_path = out_path / "failures.csv"
    _write_csv(
        failures_path,
        ["provider", "id", "source_lang", "target_lang", "source_text", "error", "latency_ms"],
        _failure_rows(raw_by_provider),
    )

    json_path = out_path / "report.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    markdown_path = out_path / "report.md"
    markdown_path.write_text(_render_markdown(report, config), encoding="utf-8")

    html_path = out_path / "report.html"
    html_path.write_text(_render_html(report, config), encoding="utf-8")

    return {
        "summary_csv": summary_path,
        "overall_csv": overall_path,
        "predictions_csv": predictions_path,
        "failures_csv": failures_path,
        "report_json": json_path,
        "report_md": markdown_path,
        "report_html": html_path,
    }
