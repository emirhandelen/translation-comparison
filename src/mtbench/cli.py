"""Command-line interface for mtbench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .config import (
    ConfigError,
    clone_config,
    enabled_provider_names,
    load_config,
    load_dotenv,
)
from .data import DataError, dataset_summary, load_records
from .env_check import collect_env_info, render_env_report
from .metrics import evaluate_run
from .providers import ProviderConfigError, ProviderError
from .report import write_outputs
from .runner import load_raw_results, run_benchmark, select_provider_names

DEFAULT_CONFIG = "configs/pilot.yaml"


def _config_parent() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"Path to YAML config (default: {DEFAULT_CONFIG})",
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mtbench",
        description="Compare Google Cloud Translation with local Hugging Face translation models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    config_parent = _config_parent()

    sub.add_parser(
        "list-providers",
        parents=[config_parent],
        help="List providers in the config without loading any models",
    )

    env_parser = sub.add_parser(
        "check-env",
        parents=[config_parent],
        help="Check Python, PyTorch/CUDA, optional packages and credentials",
    )
    env_parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit with status 1 unless a CUDA GPU is usable by PyTorch",
    )

    run_parser = sub.add_parser(
        "run",
        parents=[config_parent],
        help="Translate the configured dataset, score it, and write reports",
    )
    run_parser.add_argument(
        "--providers",
        help="Comma-separated provider names (default: all enabled providers)",
    )
    run_parser.add_argument("--limit", type=int, help="Only run the first N segments")
    run_parser.add_argument(
        "--force", action="store_true", help="Ignore cached translations and call providers again"
    )
    run_parser.add_argument(
        "--data",
        action="append",
        help="Override data path(s); can be passed multiple times",
    )
    run_parser.add_argument("--run-name", help="Override run_name from the config")
    run_parser.add_argument(
        "--skip-report", action="store_true", help="Only write raw results; skip metrics/report"
    )

    report_parser = sub.add_parser(
        "report",
        parents=[config_parent],
        help="Recompute metrics and reports from existing raw results",
    )
    report_parser.add_argument("--run-name", help="Override run_name from the config")
    report_parser.add_argument(
        "--providers", help="Comma-separated providers to include (default: all raw files)"
    )

    validate_parser = sub.add_parser(
        "validate-data",
        parents=[config_parent],
        help="Validate JSONL data files and print a summary",
    )
    validate_parser.add_argument(
        "--data", action="append", required=True, help="JSONL file to validate; repeatable"
    )
    return parser


def _split_names(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def cmd_list_providers(config: dict[str, Any]) -> int:
    print(f"Config: {config.get('run_name')} ({len(config['languages'])} languages)")
    print("")
    for name, spec in config["providers"].items():
        enabled = "enabled" if spec.get("enabled") else "disabled"
        model = spec.get("model_id") or spec.get("model") or "-"
        ptype = spec.get("type", "?")
        extra = ""
        env_name = spec.get("api_key_env")
        if ptype == "google_nmt":
            import os

            if not os.environ.get(str(env_name or "GOOGLE_TRANSLATE_API_KEY")):
                extra = f"  [needs {env_name or 'GOOGLE_TRANSLATE_API_KEY'}]"
        print(f"  {name:<16} {ptype:<18} {enabled:<8} model={model}{extra}")
    print("")
    print("Enabled by default: " + (", ".join(enabled_provider_names(config)) or "none"))
    return 0


def _apply_common_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = clone_config(config)
    if getattr(args, "run_name", None):
        config["run_name"] = args.run_name
    if getattr(args, "data", None):
        config["data"]["paths"] = list(args.data)
    return config


def _print_run_summary(report: dict[str, Any], paths: dict[str, Path]) -> None:
    print("")
    print(f"Run: {report['run_name']}  (baseline: {report['baseline']})")
    print(
        f"{'provider':<16} {'segments':>8} {'fail%':>7} {'chrF++':>8} "
        f"{'BLEU':>7} {'COMET':>7} {'p50 ms':>9} {'est $':>10}"
    )
    for name, provider in report["providers"].items():
        m = provider["overall"]
        def fmt(value: Any, digits: int = 2) -> str:
            return "n/a" if value is None else f"{float(value):.{digits}f}"
        print(
            f"{name:<16} {int(m.get('n') or 0):>8} "
            f"{(float(m.get('failure_rate') or 0.0) * 100):>6.1f}% "
            f"{fmt(m.get('chrf')):>8} {fmt(m.get('bleu')):>7} {fmt(m.get('comet')):>7} "
            f"{fmt(m.get('latency_p50_ms'), 1):>9} {fmt(m.get('est_cost_usd'), 4):>10}"
        )
    print("")
    print("Reports:")
    for key in ("report_md", "report_html", "summary_csv", "predictions_csv", "report_json"):
        if key in paths:
            print(f"  {key}: {paths[key]}")


def cmd_check_env(config: dict[str, Any], args: argparse.Namespace) -> int:
    info = collect_env_info(config)
    print(render_env_report(info))
    if args.require_cuda and not info["cuda"].get("available"):
        print(
            "[mtbench] error: --require-cuda was requested but CUDA is not available",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_run(config: dict[str, Any], args: argparse.Namespace) -> int:
    config = _apply_common_overrides(config, args)
    provider_names = _split_names(args.providers)
    raw_by_provider, out_root = run_benchmark(
        config,
        provider_names=provider_names,
        limit=args.limit,
        force=args.force,
        data_paths=config["data"]["paths"],
    )
    if args.skip_report:
        print(f"[mtbench] raw results written to {out_root / 'raw'}")
        return 0
    report = evaluate_run(str(config["run_name"]), raw_by_provider, config)
    paths = write_outputs(report, raw_by_provider, out_root, config)
    _print_run_summary(report, paths)
    return 0


def cmd_report(config: dict[str, Any], args: argparse.Namespace) -> int:
    config = _apply_common_overrides(config, args)
    out_root = Path(config["output_dir"]) / str(config["run_name"])
    raw_by_provider = load_raw_results(out_root, _split_names(args.providers))
    report = evaluate_run(str(config["run_name"]), raw_by_provider, config)
    paths = write_outputs(report, raw_by_provider, out_root, config)
    _print_run_summary(report, paths)
    return 0


def cmd_validate_data(config: dict[str, Any], args: argparse.Namespace) -> int:
    records = load_records(args.data, config=None)
    summary = dataset_summary(records)
    print(f"Valid: {summary['n_records']} records, {summary['n_with_reference']} with references")
    print("Pairs:")
    for pair, count in summary["pairs"].items():
        print(f"  {pair}: {count}")
    print("Domains:")
    for domain, count in summary["domains"].items():
        print(f"  {domain}: {count}")
    # Also check that all languages exist in the config, without filtering rows.
    missing = sorted(
        {
            lang
            for record in records
            for lang in (record.source_lang, record.target_lang)
            if lang not in config["languages"]
        }
    )
    if missing:
        print(
            "Warning: these languages are not in the config 'languages' mapping: "
            + ", ".join(missing),
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "list-providers":
            return cmd_list_providers(config)
        if args.command == "check-env":
            return cmd_check_env(config, args)
        if args.command == "run":
            return cmd_run(config, args)
        if args.command == "report":
            return cmd_report(config, args)
        if args.command == "validate-data":
            return cmd_validate_data(config, args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ConfigError, DataError, ProviderConfigError, ProviderError, FileNotFoundError) as exc:
        print(f"[mtbench] error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[mtbench] interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
