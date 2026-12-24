"""Provider interface and shared helpers."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..config import language_code, language_name


class ProviderError(RuntimeError):
    """A translation request failed."""


class ProviderConfigError(ProviderError):
    """A provider is misconfigured or missing dependencies/credentials."""


class ProviderAuthError(ProviderError):
    """Credentials were rejected; retrying every segment will not help."""


@dataclass
class TranslationResult:
    text: str
    input_chars: int
    output_chars: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # Optional per-call model identifier (used by routed/selected providers).
    model: str | None = None


class BaseProvider(ABC):
    type_name = "base"

    def __init__(self, name: str, config: dict[str, Any], languages: dict[str, Any]):
        self.name = name
        self.config = config
        self.languages = languages

    @property
    def model(self) -> str:
        return str(self.config.get("model_id") or self.config.get("model") or self.type_name)

    def code(self, lang: str, provider_key: str) -> str:
        return language_code(self.languages, lang, provider_key)

    def language_name(self, lang: str) -> str:
        return language_name(self.languages, lang)

    def cache_fingerprint(self) -> dict[str, Any]:
        """Settings that affect the output; included in cache keys."""
        return {"type": self.type_name, "model": self.model}

    def cache_key(self, text: str, source_lang: str, target_lang: str) -> str:
        payload = {
            "fingerprint": self.cache_fingerprint(),
            "source_lang": source_lang,
            "target_lang": target_lang,
            "text": text,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @abstractmethod
    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        raise NotImplementedError

    def close(self) -> None:
        """Release models/sessions. Safe to call multiple times."""
