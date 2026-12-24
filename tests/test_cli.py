import json
from pathlib import Path

import yaml

from mtbench import cli, runner
from mtbench.config import clone_config, load_config
from mtbench.data import write_jsonl
from tests.test_runner import FakeProvider

ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path):
    cfg = load_config(ROOT / "configs" / "pilot.yaml")
    cfg = clone_config(cfg)
    cfg["run_name"] = "cli_unit"
    cfg["output_dir"] = str(tmp_path / "results")
    cfg["data"]["paths"] = [str(tmp_path / "data.jsonl")]
    cfg["providers"] = {
        "fake": {
            "type": "nllb_local",
            "enabled": True,
            "model_id": "fake-model",
            "price_usd_per_million_input_chars": 0.0,
            "price_usd_per_million_output_chars": 0.0,
            "compute_usd_per_hour": 0.0,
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
                "domain": "tweet",
            },
            {
                "id": "r2",
                "source_lang": "ar",
                "target_lang": "en",
                "source_text": "أريد شراء هذا",
                "reference": "I want to buy this",
                "domain": "comment",
            },
        ],
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return config_path


def test_cli_list_and_validate(monkeypatch, tmp_path, capsys):
    config_path = _write_config(tmp_path)
    assert cli.main(["list-providers", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "fake" in out
    assert "Enabled by default: fake" in out

    assert (
        cli.main(
            [
                "validate-data",
                "--config",
                str(config_path),
                "--data",
                str(tmp_path / "data.jsonl"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Valid: 2 records" in out
    assert "sw->en: 1" in out


def test_per_language_config_is_valid(capsys):
    config_path = ROOT / "configs" / "per_language.yaml"
    assert cli.main(["list-providers", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "hy_mt3_7b" in out
    assert "index_translate_9b" in out
    assert "opus_mt_ar_en" in out
    assert "translategemma_27b" in out


def test_cli_check_env(tmp_path, capsys):
    config_path = _write_config(tmp_path)
    assert cli.main(["check-env", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "CUDA available:" in out
    assert "Providers in config" in out
    assert "fake" in out

    from mtbench.env_check import collect_env_info

    if not collect_env_info()["cuda"]["available"]:
        assert (
            cli.main(["check-env", "--config", str(config_path), "--require-cuda"]) == 1
        )
        assert "--require-cuda" in capsys.readouterr().err


def test_cli_run_and_report(monkeypatch, tmp_path, capsys):
    config_path = _write_config(tmp_path)
    calls = []

    def fake_build(name, config, languages):
        return FakeProvider(name, config["providers"][name], languages, calls)

    monkeypatch.setattr(runner, "build_provider", fake_build)
    assert cli.main(["run", "--config", str(config_path), "--providers", "fake"]) == 0
    out = capsys.readouterr().out
    assert "Run: cli_unit" in out
    run_dir = tmp_path / "results" / "cli_unit"
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "raw" / "fake.jsonl").is_file()

    # report subcommand should work from raw results alone, without calling providers.
    calls.clear()
    assert cli.main(["report", "--config", str(config_path)]) == 0
    assert calls == []
    data = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert data["providers"]["fake"]["overall"]["n"] == 2


def test_cli_missing_google_key_is_clean_error(monkeypatch, tmp_path, capsys):
    config_path = _write_config(tmp_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["providers"] = {
        "google_nmt": {
            "type": "google_nmt",
            "enabled": True,
            "model": "nmt",
            "api_key_env": "MISSING_GOOGLE_KEY_FOR_TEST",
        }
    }
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    monkeypatch.delenv("MISSING_GOOGLE_KEY_FOR_TEST", raising=False)
    assert cli.main(["run", "--config", str(config_path)]) == 1
    captured = capsys.readouterr()
    assert "MISSING_GOOGLE_KEY_FOR_TEST" in captured.err
    assert "Traceback" not in captured.err
