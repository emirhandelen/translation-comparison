#!/usr/bin/env python3
"""Pick the best open-weight model per language pair and compare it to Google.

After running Google NMT and several open-weight candidates into the same run
directory, this script:

1. Scores each candidate per language pair (corpus chrF++ by default).
2. Picks the highest-scoring candidate for each pair.
3. Builds a final report with providers `google_nmt` vs `open_weight_best`,
   where `open_weight_best` uses the winning model for each language.

Usage:
    python scripts/select_best_per_language.py \
        --run-dir results/per_language_tournament \
        --metric chrf
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mtbench.config import load_config  # noqa: E402
from mtbench.metrics import CometScorer, evaluate_run  # noqa: E402
from mtbench.report import write_outputs  # noqa: E402
from mtbench.runner import load_raw_results  # noqa: E402
from mtbench.selection import (  # noqa: E402
    render_selection_markdown,
    select_best_per_pair,
    selection_csv_rows,
)

SELECTION_COLUMNS = [
    "pair",
    "source_lang",
    "target_lang",
    "metric",
    "n_segments",
    "baseline_provider",
    "baseline_model",
    "baseline_score",
    "best_provider",
    "best_model",
    "best_score",
    "delta",
]


def _split(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _load_run_config(args: argparse.Namespace, run_dir: Path) -> dict:
    if args.config:
        return load_config(args.config)
    snapshot = run_dir / "config.json"
    if snapshot.is_file():
        return json.loads(snapshot.read_text(encoding="utf-8"))
    raise SystemExit(
        f"No --config given and no config snapshot found at {snapshot}. "
        "Pass --config configs/per_language.yaml."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        default="results/per_language_tournament",
        help="Run directory containing raw/<provider>.jsonl and config.json",
    )
    parser.add_argument(
        "--config",
        help="Config path (default: config.json snapshot inside --run-dir)",
    )
    parser.add_argument("--baseline", default=None, help="Baseline provider (default: config report.baseline or google_nmt)")
    parser.add_argument("--candidates", help="Comma-separated candidate providers (default: all non-baseline raw files)")
    parser.add_argument(
        "--metric",
        default="chrf",
        choices=["chrf", "bleu", "comet"],
        help="Metric used to pick the best candidate per language pair",
    )
    parser.add_argument("--min-segments", type=int, default=1)
    parser.add_argument("--run-name", help="Name for the combined report")
    parser.add_argument("--out-dir", help="Output directory (default: <run-dir>/best_per_language)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")
    config = _load_run_config(args, run_dir)
    baseline = args.baseline or str(config.get("report", {}).get("baseline") or "google_nmt")
    raw_by_provider = load_raw_results(run_dir)

    comet_scorer = None
    if args.metric == "comet":
        metrics_cfg = config.get("metrics", {})
        try:
            comet_scorer = CometScorer(
                model_name=str(metrics_cfg.get("comet_model", "Unbabel/wmt22-comet-da")),
                batch_size=int(metrics_cfg.get("comet_batch_size", 8)),
                gpus=int(metrics_cfg.get("comet_gpus", 0)),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[select-best] error: could not load COMET: {exc}", file=sys.stderr)
            return 1

    try:
        selection = select_best_per_pair(
            raw_by_provider,
            config,
            baseline=baseline,
            candidates=_split(args.candidates),
            metric=args.metric,
            min_segments=args.min_segments,
            comet_scorer=comet_scorer,
        )
    except ValueError as exc:
        print(f"[select-best] error: {exc}", file=sys.stderr)
        return 1

    if not selection["selected"]:
        print(
            "[select-best] error: no candidate produced a valid score. "
            "Check references and that candidates ran on the same language pairs.",
            file=sys.stderr,
        )
        return 1

    run_name = args.run_name or f"{run_dir.name}_best"
    combined_config = selection["combined_config"]
    if args.metric == "comet":
        combined_config.setdefault("metrics", {})["compute_comet"] = True
    report = evaluate_run(
        run_name,
        selection["combined_raw"],
        combined_config,
        comet_scorer=comet_scorer,
    )

    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "best_per_language"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = write_outputs(report, selection["combined_raw"], out_dir, combined_config)

    csv_path = out_dir / "best_models.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SELECTION_COLUMNS)
        writer.writeheader()
        for row in selection_csv_rows(selection):
            writer.writerow(row)

    json_path = out_dir / "best_models.json"
    json_payload = {
        "run_name": run_name,
        "baseline": selection["baseline"],
        "metric": selection["metric"],
        "candidates": selection["candidates"],
        "selected": selection["selected"],
        "baselines": selection["baselines"],
        "leaderboards": selection["leaderboards"],
        "unselected": selection["unselected"],
    }
    json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    markdown_path = out_dir / "best_per_language.md"
    markdown = render_selection_markdown(selection, run_name=run_name)
    markdown += (
        "\n## Full comparison report\n\n"
        f"- HTML: `{paths['report_html']}`\n"
        f"- Markdown: `{paths['report_md']}`\n"
        f"- Summary CSV: `{paths['summary_csv']}`\n"
        f"- Predictions CSV: `{paths['predictions_csv']}`\n"
        f"- Selection CSV: `{csv_path}`\n"
        f"- Selection JSON: `{json_path}`\n"
    )
    markdown_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    print("")
    print(f"Selection written to {out_dir}")
    print(f"  {markdown_path}")
    print(f"  {paths['report_html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
