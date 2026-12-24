"""Provider factory."""

from __future__ import annotations

from typing import Any

from .base import (
    BaseProvider,
    ProviderAuthError,
    ProviderConfigError,
    ProviderError,
    TranslationResult,
)
from .google_nmt import GoogleNMTProvider
from .hf_seq2seq import HFSeq2SeqProvider
from .nllb import NLLBProvider
from .openai_compat import OpenAICompatibleProvider
from .seamless import SeamlessProvider

PROVIDER_CLASSES: dict[str, type[BaseProvider]] = {
    "google_nmt": GoogleNMTProvider,
    "nllb_local": NLLBProvider,
    "seamless_local": SeamlessProvider,
    "hf_seq2seq_local": HFSeq2SeqProvider,
    "openai_compatible": OpenAICompatibleProvider,
}

__all__ = [
    "BaseProvider",
    "ProviderAuthError",
    "ProviderConfigError",
    "ProviderError",
    "TranslationResult",
    "PROVIDER_CLASSES",
    "build_provider",
]


def build_provider(
    name: str, config: dict[str, Any], languages: dict[str, Any]
) -> BaseProvider:
    providers = config.get("providers", {})
    if name not in providers:
        raise ProviderConfigError(
            f"Provider {name!r} is not defined. Known: {', '.join(providers)}"
        )
    spec = providers[name]
    provider_type = spec.get("type")
    cls = PROVIDER_CLASSES.get(provider_type)
    if cls is None:
        raise ProviderConfigError(
            f"Provider {name!r} has unknown type {provider_type!r}. "
            f"Known types: {', '.join(sorted(PROVIDER_CLASSES))}"
        )
    return cls(name=name, config=spec, languages=languages)
