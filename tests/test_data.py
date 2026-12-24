import json
from pathlib import Path

import pytest

from mtbench.config import load_config
from mtbench.data import (
    DataError,
    dataset_summary,
    load_records,
    record_from_dict,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]


def _record(**overrides):
    base = {
        "id": "r1",
        "source_lang": "sw",
        "target_lang": "en",
        "source_text": "Habari yako",
        "reference": "How are you",
        "domain": "tweet",
    }
    base.update(overrides)
    return base


def test_load_flores_pilot():
    config = load_config(ROOT / "configs" / "pilot.yaml")
    records = load_records([ROOT / "data" / "flores_pilot.jsonl"], config)
    assert len(records) == 450
    summary = dataset_summary(records)
    assert summary["pairs"] == {"ar->en": 150, "sw->en": 150, "tr->en": 150}
    assert summary["n_with_reference"] == 450
    assert all(r.source_text and r.reference for r in records)


def test_filters_and_limit(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(
        path,
        [
            _record(id="a", source_lang="sw", domain="tweet"),
            _record(id="b", source_lang="ar", domain="comment"),
            _record(id="c", source_lang="sw", domain="comment"),
        ],
    )
    config = load_config(ROOT / "configs" / "pilot.yaml")
    config["data"]["source_langs"] = ["sw"]
    config["data"]["domains"] = ["comment"]
    records = load_records([path], config)
    assert [r.id for r in records] == ["c"]
    with pytest.raises(DataError, match="No records"):
        load_records([path], config, limit=0)
    assert len(load_records([path], config=None, limit=2)) == 2


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [_record(id="dup"), _record(id="dup")])
    with pytest.raises(DataError, match="duplicate"):
        load_records([path])


def test_invalid_json_reports_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "ok", "source_lang": "sw", "target_lang": "en", "source_text": "x"}\nnot json\n')
    with pytest.raises(DataError, match="bad.jsonl:2"):
        load_records([path])


def test_required_fields():
    with pytest.raises(DataError, match="source_text"):
        record_from_dict(_record(source_text="  "))
    with pytest.raises(DataError, match="id"):
        record_from_dict(_record(id=123))
    with pytest.raises(DataError, match="reference"):
        record_from_dict(_record(reference=123))
    record = record_from_dict(_record(reference="  "))
    assert record.reference is None
    assert record.domain == "tweet"


def test_unknown_language_rejected_by_config(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [_record(source_lang="xx")])
    config = load_config(ROOT / "configs" / "pilot.yaml")
    with pytest.raises(DataError, match="xx"):
        load_records([path], config)


def test_empty_selection_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [_record(source_lang="sw")])
    config = load_config(ROOT / "configs" / "pilot.yaml")
    config["data"]["source_langs"] = ["tr"]
    with pytest.raises(DataError, match="No records"):
        load_records([path], config)
