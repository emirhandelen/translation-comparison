"""Configuration loading and small helpers."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class ConfigError(ValueError):
    """Raised when the benchmark configuration is invalid."""


def load_dotenv(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding env vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ConfigError(f"Config must be a mapping: {config_path}")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    for key in ("run_name", "output_dir", "data", "languages", "providers"):
        if key not in config:
            raise ConfigError(f"Missing required top-level config key: {key!r}")
    if not isinstance(config["languages"], dict) or not config["languages"]:
        raise ConfigError("'languages' must be a non-empty mapping")
    for lang, spec in config["languages"].items():
        if not isinstance(spec, dict):
            raise ConfigError(f"Language {lang!r} must be a mapping")
        for provider_key in ("google", "nllb", "seamless"):
            if provider_key not in spec:
                raise ConfigError(
                    f"Language {lang!r} is missing provider code {provider_key!r}"
                )
    providers = config["providers"]
    if not isinstance(providers, dict) or not providers:
        raise ConfigError("'providers' must be a non-empty mapping")
    for name, spec in providers.items():
        if not isinstance(name, str) or not _PROVIDER_NAME_RE.match(name):
            raise ConfigError(
                f"Provider name {name!r} is invalid; use letters, digits, '_', '-' or '.' only"
            )
        if not isinstance(spec, dict):
            raise ConfigError(f"Provider {name!r} must be a mapping")
        if "type" not in spec:
            raise ConfigError(f"Provider {name!r} is missing 'type'")
    data_cfg = config["data"]
    if not isinstance(data_cfg, dict) or not data_cfg.get("paths"):
        raise ConfigError("'data.paths' must contain at least one JSONL file")
    if not isinstance(data_cfg["paths"], list):
        raise ConfigError("'data.paths' must be a list")


def clone_config(config: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(config)


def language_code(languages: dict[str, Any], lang: str, provider_key: str) -> str:
    """Return the provider-specific code for a canonical language key."""
    if lang not in languages:
        raise ConfigError(
            f"Language {lang!r} is not defined in config 'languages'. "
            f"Known: {', '.join(sorted(languages))}"
        )
    spec = languages[lang]
    if provider_key not in spec or not spec[provider_key]:
        raise ConfigError(
            f"Language {lang!r} has no {provider_key!r} code in config 'languages'"
        )
    return str(spec[provider_key])


def language_name(languages: dict[str, Any], lang: str) -> str:
    spec = languages.get(lang, {})
    return str(spec.get("name") or lang)


def language_script(languages: dict[str, Any], lang: str) -> str | None:
    spec = languages.get(lang, {})
    script = spec.get("script")
    return str(script) if script else None


def enabled_provider_names(config: dict[str, Any]) -> list[str]:
    return [
        name
        for name, spec in config["providers"].items()
        if spec.get("enabled", False)
    ]


def provider_settings(config: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in config["providers"]:
        raise ConfigError(
            f"Provider {name!r} is not defined. Known: {', '.join(config['providers'])}"
        )
    return config["providers"][name]


def get_env_value(env_name: str, default: str | None = None) -> str | None:
    value = os.environ.get(env_name)
    if value is None or value == "":
        return default
    return value
