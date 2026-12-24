import json
from pathlib import Path

import pytest

from mtbench import runner
from mtbench.config import clone_config, load_config
from mtbench.data import write_jsonl
from mtbench.providers.base import (
    BaseProvider,
    ProviderAuthError,
    ProviderError,
    TranslationResult,
)

ROOT = Path(__file__).resolve().parents[1]


class FakeProvider(BaseProvider):
    type_name = "fake"

    def __init__(
        self,
        name,
        config,
        languages,
        calls,
        *,
        fail_texts=(),
        auth_fail_at=None,
        result_model=None,
    ):
        super().__init__(name, config, languages)
        self.calls = calls
        self.fail_texts = set(fail_texts)
        self.auth_fail_at = auth_fail_at
        self.result_model = result_model
        self.closed = False

    @property
    def model(self):
        return "fake-model"

    def translate(self, text, source_lang, target_lang):
        self.calls.append((source_lang, target_lang, text))
        if self.auth_fail_at is not None and len(self.calls) >= self.auth_fail_at:
            raise ProviderAuthError("invalid key")
        if text in self.fail_texts:
            raise ProviderError("boom")
        out = f"[{target_lang}] {text}"
        return TranslationResult(
            text=out,
            input_chars=len(text),
            output_chars=len(out),
            input_tokens=3,
            output_tokens=4,
            extra={"ok": True},
            model=self.result_model,
        )

    def close(self):
        self.closed = True


@pytest.fixture
def base_config(tmp_path):
    cfg = load_config(ROOT / "configs" / "pilot.yaml")
    cfg = clone_config(cfg)
    cfg["run_name"] = "unit_run"
    cfg["output_dir"] = str(tmp_path / "results")
    cfg["data"]["paths"] = [str(tmp_path / "data.jsonl")]
    cfg["providers"] = {
        "fake": {
            "type": "nllb_local",
            "enabled": True,
            "model_id": "fake-model",
            "num_beams": 4,
        }
    }
    write_jsonl(
        tmp_path / "data.jsonl",
        [
            {
                "id": "r1",
                "source_lang": "sw",
                "target_lang": "en",
                "source_text": "Habari yako",
                "reference": "How are you",
            },
            {
                "id": "r2",
                "source_lang": "ar",
                "target_lang": "en",
                "source_text": "أريد شراء هذا",
                "reference": "I want to buy this",
            },
            {
                "id": "r3",
                "source_lang": "tr",
                "target_lang": "en",
                "source_text": "Bu çok güzel",
                "reference": "This is very nice",
            },
        ],
    )
    return cfg


def _install_fake(monkeypatch, calls, **kwargs):
    created = []

    def fake_build(name, config, languages):
        provider = FakeProvider(name, config["providers"][name], languages, calls, **kwargs)
        created.append(provider)
        return provider

    monkeypatch.setattr(runner, "build_provider", fake_build)
    return created


def test_run_writes_raw_and_caches(monkeypatch, base_config, tmp_path):
    calls = []
    created = _install_fake(monkeypatch, calls)
    raw, out_root = runner.run_benchmark(base_config, progress=False)

    assert len(calls) == 3
    assert len(raw["fake"]) == 3
    assert created[0].closed is True
    assert all(row["error"] is None for row in raw["fake"])
    assert all(row["cached"] is False for row in raw["fake"])
    assert raw["fake"][0]["hypothesis"] == "[en] Habari yako"
    assert raw["fake"][0]["input_tokens"] == 3
    assert raw["fake"][0]["output_tokens"] == 4
    assert (out_root / "raw" / "fake.jsonl").is_file()
    assert (out_root / "config.json").is_file()
    snapshot = json.loads((out_root / "config.json").read_text(encoding="utf-8"))
    assert snapshot["run_name"] == "unit_run"

    # Second run uses the cache and does not call the provider.
    calls.clear()
    raw2, _ = runner.run_benchmark(base_config, progress=False)
    assert calls == []
    assert all(row["cached"] is True for row in raw2["fake"])
    assert all(row["latency_ms"] is None for row in raw2["fake"])
    assert [row["hypothesis"] for row in raw2["fake"]] == [row["hypothesis"] for row in raw["fake"]]

    # Force bypasses the cache.
    calls.clear()
    raw3, _ = runner.run_benchmark(base_config, progress=False, force=True)
    assert len(calls) == 3
    assert all(row["cached"] is False for row in raw3["fake"])


def test_segment_error_is_recorded_and_retried(monkeypatch, base_config):
    calls = []
    _install_fake(monkeypatch, calls, fail_texts={"أريد شراء هذا"})
    raw, _ = runner.run_benchmark(base_config, progress=False)
    rows = raw["fake"]
    assert len(rows) == 3
    failed = next(row for row in rows if row["id"] == "r2")
    assert failed["error"] == "ProviderError: boom"
    assert failed["hypothesis"] == ""
    assert sum(1 for row in rows if row["error"] is None) == 2

    # Errors are not cached, so the next run retries only the failed segment.
    calls.clear()
    _install_fake(monkeypatch, calls)
    raw2, _ = runner.run_benchmark(base_config, progress=False)
    assert len(calls) == 1
    assert calls[0][2] == "أريد شراء هذا"
    assert [row["cached"] for row in raw2["fake"]] == [True, False, True]
    assert all(row["error"] is None for row in raw2["fake"])


def test_auth_error_skips_remaining_and_reports_all_rows(monkeypatch, base_config):
    calls = []
    _install_fake(monkeypatch, calls, auth_fail_at=2)
    raw, _ = runner.run_benchmark(base_config, progress=False)
    rows = raw["fake"]
    assert len(rows) == 3
    assert rows[0]["error"] is None
    assert "ProviderAuthError" in rows[1]["error"]
    assert "Skipped after fatal error" in rows[2]["error"]
    assert len(calls) == 2


def test_limit_and_data_override(monkeypatch, base_config, tmp_path):
    calls = []
    _install_fake(monkeypatch, calls)
    other = tmp_path / "other.jsonl"
    write_jsonl(
        other,
        [{"id": "x1", "source_lang": "sw", "target_lang": "en", "source_text": "Habari"}],
    )
    raw, _ = runner.run_benchmark(base_config, data_paths=[other], progress=False)
    assert len(raw["fake"]) == 1
    assert raw["fake"][0]["id"] == "x1"

    calls.clear()
    raw2, _ = runner.run_benchmark(base_config, limit=2, progress=False)
    assert len(raw2["fake"]) == 2
    assert len(calls) == 2


def test_provider_source_filter_and_per_row_model(monkeypatch, base_config):
    base_config["providers"]["fake_all"] = {
        "type": "nllb_local",
        "enabled": True,
        "model_id": "fake-model",
    }
    base_config["providers"]["fake_ar"] = {
        "type": "nllb_local",
        "enabled": True,
        "model_id": "fake-model",
        "source_langs": ["ar"],
    }
    base_config["providers"]["fake_none"] = {
        "type": "nllb_local",
        "enabled": True,
        "model_id": "fake-model",
        "source_langs": ["xx"],
    }
    calls = []

    def fake_build(name, config, languages):
        result_model = "model-ar" if name == "fake_ar" else None
        return FakeProvider(
            name,
            config["providers"][name],
            languages,
            calls,
            result_model=result_model,
        )

    monkeypatch.setattr(runner, "build_provider", fake_build)
    raw, out_root = runner.run_benchmark(
        base_config,
        provider_names=["fake_all", "fake_ar", "fake_none"],
        progress=False,
    )
    assert len(raw["fake_all"]) == 3
    assert [row["id"] for row in raw["fake_ar"]] == ["r2"]
    assert raw["fake_ar"][0]["model"] == "model-ar"
    assert "fake_none" not in raw
    assert not (out_root / "raw" / "fake_none.jsonl").exists()

    # Cached per-row model is preserved.
    calls.clear()
    raw2, _ = runner.run_benchmark(
        base_config,
        provider_names=["fake_ar"],
        progress=False,
    )
    assert calls == []
    assert raw2["fake_ar"][0]["model"] == "model-ar"
    assert raw2["fake_ar"][0]["cached"] is True


def test_load_raw_results(monkeypatch, base_config):
    calls = []
    _install_fake(monkeypatch, calls)
    _, out_root = runner.run_benchmark(base_config, progress=False)
    loaded = runner.load_raw_results(out_root)
    assert list(loaded) == ["fake"]
    assert len(loaded["fake"]) == 3
    with pytest.raises(FileNotFoundError):
        runner.load_raw_results(out_root / "does-not-exist")
