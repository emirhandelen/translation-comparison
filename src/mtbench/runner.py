"""Run translation providers over a dataset with incremental caching."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import ConfigError, enabled_provider_names
from .data import Record, load_records, write_jsonl
from .providers import BaseProvider, ProviderAuthError, build_provider


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def select_provider_names(
    config: dict[str, Any], names: Iterable[str] | None = None
) -> list[str]:
    if names:
        selected = [name.strip() for name in names if name and name.strip()]
        for name in selected:
            if name not in config["providers"]:
                raise ConfigError(
                    f"Unknown provider {name!r}. Known: {', '.join(config['providers'])}"
                )
        if not selected:
            raise ConfigError("No providers selected")
        return selected
    enabled = enabled_provider_names(config)
    if not enabled:
        raise ConfigError(
            "No providers are enabled in the config. Set 'enabled: true' on at least one."
        )
    return enabled


def _read_jsonl_lenient(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                print(
                    f"[mtbench] warning: ignoring malformed cache line {path}:{line_no}",
                    file=sys.stderr,
                )
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for entry in _read_jsonl_lenient(path):
        key = entry.get("cache_key")
        if isinstance(key, str) and key:
            cache[key] = entry
    return cache


def _append_cache(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        handle.flush()


def _make_row(
    record: Record,
    provider_name: str,
    provider_type: str,
    model: str,
    cache_key: str,
    *,
    hypothesis: str = "",
    error: str | None = None,
    cached: bool = False,
    latency_ms: float | None = None,
    input_chars: int | None = None,
    output_chars: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "cache_key": cache_key,
        "provider": provider_name,
        "provider_type": provider_type,
        "model": model,
        "id": record.id,
        "source_lang": record.source_lang,
        "target_lang": record.target_lang,
        "source_text": record.source_text,
        "reference": record.reference,
        "domain": record.domain,
        "topic": record.topic,
        "intent": record.intent,
        "metadata": record.metadata,
        "hypothesis": hypothesis,
        "error": error,
        "cached": cached,
        "latency_ms": latency_ms,
        "input_chars": input_chars if input_chars is not None else len(record.source_text),
        "output_chars": output_chars if output_chars is not None else len(hypothesis),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "extra": extra or {},
        "timestamp": now_iso(),
    }


def run_benchmark(
    config: dict[str, Any],
    provider_names: Iterable[str] | None = None,
    *,
    limit: int | None = None,
    force: bool = False,
    data_paths: Iterable[str | Path] | None = None,
    progress: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], Path]:
    run_name = str(config["run_name"])
    out_root = Path(config["output_dir"]) / run_name
    raw_dir = out_root / "raw"
    cache_dir = out_root / "cache"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    paths = list(data_paths) if data_paths else list(config["data"]["paths"])
    records = load_records(paths, config, limit=limit)
    selected = select_provider_names(config, provider_names)

    snapshot_path = out_root / "config.json"
    snapshot_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    raw_by_provider: dict[str, list[dict[str, Any]]] = {}
    for provider_name in selected:
        if progress:
            print(f"[mtbench] {provider_name}: loading provider...", flush=True)
        provider: BaseProvider = build_provider(
            provider_name, config, config["languages"]
        )
        model = provider.model
        provider_type = provider.type_name
        cache_path = cache_dir / f"{provider_name}.jsonl"
        cache = {} if force else _load_cache(cache_path)

        provider_spec = config["providers"].get(provider_name, {})
        provider_records = records
        source_filter = set(provider_spec.get("source_langs") or [])
        target_filter = set(provider_spec.get("target_langs") or [])
        if source_filter:
            provider_records = [r for r in provider_records if r.source_lang in source_filter]
        if target_filter:
            provider_records = [r for r in provider_records if r.target_lang in target_filter]
        if not provider_records:
            if progress:
                print(
                    f"[mtbench] {provider_name}: no records match its source_langs/target_langs filter; skipping",
                    file=sys.stderr,
                    flush=True,
                )
            provider.close()
            continue

        rows: list[dict[str, Any]] = []
        started = time.time()
        new_calls = 0
        cached_calls = 0
        try:
            total = len(provider_records)
            for index, record in enumerate(provider_records, start=1):
                cache_key = provider.cache_key(
                    record.source_text, record.source_lang, record.target_lang
                )
                cached_entry = cache.get(cache_key)
                if (
                    not force
                    and cached_entry
                    and not cached_entry.get("error")
                    and str(cached_entry.get("text") or "").strip()
                ):
                    cached_calls += 1
                    rows.append(
                        _make_row(
                            record,
                            provider_name,
                            provider_type,
                            str(cached_entry.get("model") or model),
                            cache_key,
                            hypothesis=str(cached_entry["text"]),
                            cached=True,
                            latency_ms=None,
                            input_chars=cached_entry.get("input_chars"),
                            output_chars=cached_entry.get("output_chars"),
                            input_tokens=cached_entry.get("input_tokens"),
                            output_tokens=cached_entry.get("output_tokens"),
                            extra=cached_entry.get("extra") or {},
                        )
                    )
                    if progress and (index % 25 == 0 or index == total):
                        print(
                            f"[mtbench] {provider_name}: {index}/{total} "
                            f"(cached={cached_calls}, new={new_calls})",
                            flush=True,
                        )
                    continue

                started_call = time.perf_counter()
                try:
                    result = provider.translate(
                        record.source_text, record.source_lang, record.target_lang
                    )
                    latency_ms = (time.perf_counter() - started_call) * 1000.0
                    hypothesis = (result.text or "").strip()
                    if not hypothesis:
                        raise ValueError("provider returned an empty translation")
                    new_calls += 1
                    row_model = result.model or model
                    entry = {
                        "cache_key": cache_key,
                        "text": hypothesis,
                        "model": row_model,
                        "input_chars": result.input_chars,
                        "output_chars": result.output_chars,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "extra": result.extra,
                    }
                    _append_cache(cache_path, entry)
                    cache[cache_key] = entry
                    rows.append(
                        _make_row(
                            record,
                            provider_name,
                            provider_type,
                            row_model,
                            cache_key,
                            hypothesis=hypothesis,
                            cached=False,
                            latency_ms=latency_ms,
                            input_chars=result.input_chars,
                            output_chars=result.output_chars,
                            input_tokens=result.input_tokens,
                            output_tokens=result.output_tokens,
                            extra=result.extra,
                        )
                    )
                except ProviderAuthError as exc:
                    latency_ms = (time.perf_counter() - started_call) * 1000.0
                    error = f"{type(exc).__name__}: {exc}"
                    rows.append(
                        _make_row(
                            record,
                            provider_name,
                            provider_type,
                            model,
                            cache_key,
                            error=error,
                            latency_ms=latency_ms,
                        )
                    )
                    for remaining in provider_records[index:]:
                        remaining_key = provider.cache_key(
                            remaining.source_text, remaining.source_lang, remaining.target_lang
                        )
                        rows.append(
                            _make_row(
                                remaining,
                                provider_name,
                                provider_type,
                                model,
                                remaining_key,
                                error=f"Skipped after fatal error: {exc}",
                            )
                        )
                    print(
                        f"[mtbench] {provider_name}: fatal auth error; skipping remaining segments: {exc}",
                        file=sys.stderr,
                    )
                    break
                except Exception as exc:  # noqa: BLE001 - one bad segment must not kill the run
                    latency_ms = (time.perf_counter() - started_call) * 1000.0
                    error = f"{type(exc).__name__}: {exc}"
                    rows.append(
                        _make_row(
                            record,
                            provider_name,
                            provider_type,
                            model,
                            cache_key,
                            error=error,
                            latency_ms=latency_ms,
                        )
                    )

                if progress and (index % 10 == 0 or index == total):
                    elapsed = time.time() - started
                    print(
                        f"[mtbench] {provider_name}: {index}/{total} "
                        f"(cached={cached_calls}, new={new_calls}, elapsed={elapsed:.1f}s)",
                        flush=True,
                    )
        finally:
            provider.close()

        raw_by_provider[provider_name] = rows
        write_jsonl(raw_dir / f"{provider_name}.jsonl", rows)
        errors = sum(1 for row in rows if row.get("error"))
        if progress:
            print(
                f"[mtbench] {provider_name}: wrote {len(rows)} rows "
                f"({errors} errors, {cached_calls} cached, {new_calls} new) -> "
                f"{raw_dir / (provider_name + '.jsonl')}",
                flush=True,
            )

    return raw_by_provider, out_root


def load_raw_results(
    out_root: str | Path, provider_names: Iterable[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    raw_dir = Path(out_root) / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"No raw results directory found: {raw_dir}")
    if provider_names:
        names = [name.strip() for name in provider_names if name and name.strip()]
        files = [raw_dir / f"{name}.jsonl" for name in names]
    else:
        files = sorted(raw_dir.glob("*.jsonl"))

    results: dict[str, list[dict[str, Any]]] = {}
    for path in files:
        if not path.is_file():
            print(f"[mtbench] warning: raw results not found for {path.stem}", file=sys.stderr)
            continue
        rows = _read_jsonl_lenient(path)
        if rows:
            results[path.stem] = rows
    if not results:
        raise FileNotFoundError(f"No raw result files found in {raw_dir}")
    return results
