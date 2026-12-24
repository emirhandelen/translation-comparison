"""Dataset loading and validation."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


class DataError(ValueError):
    """Raised when a dataset file or record is invalid."""


@dataclass
class Record:
    id: str
    source_lang: str
    target_lang: str
    source_text: str
    reference: str | None = None
    domain: str = "general"
    topic: str | None = None
    intent: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "source_text": self.source_text,
            "reference": self.reference,
            "domain": self.domain,
            "topic": self.topic,
            "intent": self.intent,
            "metadata": self.metadata,
        }


def _require_string(obj: dict[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"{where}: field {key!r} must be a non-empty string")
    return value


def record_from_dict(obj: Any, where: str = "record") -> Record:
    if not isinstance(obj, dict):
        raise DataError(f"{where}: expected a JSON object, got {type(obj).__name__}")
    record_id = _require_string(obj, "id", where)
    source_lang = _require_string(obj, "source_lang", where)
    target_lang = _require_string(obj, "target_lang", where)
    source_text = _require_string(obj, "source_text", where)

    reference = obj.get("reference")
    if reference is not None:
        if not isinstance(reference, str):
            raise DataError(f"{where}: field 'reference' must be a string or null")
        reference = reference.strip() or None

    domain = obj.get("domain") or "general"
    if not isinstance(domain, str):
        raise DataError(f"{where}: field 'domain' must be a string")

    topic = obj.get("topic")
    if topic is not None and not isinstance(topic, str):
        raise DataError(f"{where}: field 'topic' must be a string or null")

    intent = obj.get("intent")
    if intent is not None and not isinstance(intent, str):
        raise DataError(f"{where}: field 'intent' must be a string or null")

    metadata = obj.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise DataError(f"{where}: field 'metadata' must be an object")

    return Record(
        id=record_id,
        source_lang=source_lang,
        target_lang=target_lang,
        source_text=source_text,
        reference=reference,
        domain=domain,
        topic=topic,
        intent=intent,
        metadata=metadata,
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise DataError(f"Data file not found: {file_path}")
    rows: list[dict[str, Any]] = []
    with file_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DataError(f"{file_path}:{line_no}: invalid JSON: {exc}") from exc
            rows.append(obj)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_records(
    paths: Iterable[str | Path],
    config: dict[str, Any] | None = None,
    *,
    limit: int | None = None,
) -> list[Record]:
    records: list[Record] = []
    seen_ids: set[str] = set()
    for path in paths:
        for index, obj in enumerate(load_jsonl(path), start=1):
            where = f"{path} (row {index})"
            record = record_from_dict(obj, where=where)
            if record.id in seen_ids:
                raise DataError(f"{where}: duplicate record id {record.id!r}")
            seen_ids.add(record.id)
            records.append(record)

    if config is not None:
        languages = config["languages"]
        for record in records:
            for lang in (record.source_lang, record.target_lang):
                if lang not in languages:
                    raise DataError(
                        f"Record {record.id!r} uses language {lang!r}, which is not "
                        f"defined in config 'languages'. Add it to the config first."
                    )
        data_cfg = config.get("data", {})
        source_filter = set(data_cfg.get("source_langs") or [])
        target_filter = set(data_cfg.get("target_langs") or [])
        domain_filter = set(data_cfg.get("domains") or [])
        if source_filter:
            records = [r for r in records if r.source_lang in source_filter]
        if target_filter:
            records = [r for r in records if r.target_lang in target_filter]
        if domain_filter:
            records = [r for r in records if r.domain in domain_filter]

    if limit is not None:
        if limit < 0:
            raise DataError("limit must be >= 0")
        records = records[:limit]
    if not records:
        raise DataError("No records selected. Check data paths and filters.")
    return records


def dataset_summary(records: Iterable[Record]) -> dict[str, Any]:
    records = list(records)
    pairs = Counter(f"{r.source_lang}->{r.target_lang}" for r in records)
    domains = Counter(r.domain for r in records)
    with_reference = sum(1 for r in records if r.reference)
    return {
        "n_records": len(records),
        "n_with_reference": with_reference,
        "pairs": dict(sorted(pairs.items())),
        "domains": dict(sorted(domains.items())),
    }
