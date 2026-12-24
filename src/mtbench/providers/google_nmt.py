"""Google Cloud Translation - Basic (v2) provider, NMT model."""

from __future__ import annotations

import html
import os
import random
import time
from typing import Any

import requests

from .base import (
    BaseProvider,
    ProviderAuthError,
    ProviderConfigError,
    ProviderError,
    TranslationResult,
)

DEFAULT_ENDPOINT = "https://translation.googleapis.com/language/translate/v2"
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class GoogleNMTProvider(BaseProvider):
    type_name = "google_nmt"

    def __init__(self, name: str, config: dict[str, Any], languages: dict[str, Any]):
        super().__init__(name, config, languages)
        env_name = str(config.get("api_key_env", "GOOGLE_TRANSLATE_API_KEY"))
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderConfigError(
                f"Provider {name!r}: environment variable {env_name} is not set. "
                "Add a Google Cloud Translation API key to .env (see .env.example) "
                "or disable this provider."
            )
        self._api_key = api_key
        self.endpoint = str(config.get("endpoint") or DEFAULT_ENDPOINT)
        self.timeout_s = float(config.get("timeout_s", 30))
        self.max_retries = int(config.get("max_retries", 4))
        self.session = requests.Session()

    @property
    def model(self) -> str:
        return str(self.config.get("model") or "nmt")

    def cache_fingerprint(self) -> dict[str, Any]:
        return {"type": self.type_name, "model": self.model}

    def _error_message(self, response: requests.Response) -> str:
        message = ""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, dict):
                    message = str(error.get("message") or "")
                elif error:
                    message = str(error)
        except ValueError:
            message = response.text[:500]
        if not message:
            message = response.text[:500]
        message = message.replace(self._api_key, "***")
        return " ".join(message.split())[:500]

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    self.endpoint,
                    params={"key": self._api_key},
                    json=payload,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}"
                if attempt < self.max_retries:
                    self._sleep(attempt, None)
                    continue
                raise ProviderError(f"Google Translate request failed: {last_error}") from None

            if response.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                self._sleep(attempt, response.headers.get("Retry-After"))
                last_error = f"HTTP {response.status_code}"
                continue

            if response.status_code >= 400:
                message = self._error_message(response)
                if response.status_code in (401, 403):
                    raise ProviderAuthError(
                        f"Google Translate rejected the credentials (HTTP {response.status_code}): {message}"
                    )
                raise ProviderError(
                    f"Google Translate HTTP {response.status_code}: {message}"
                )

            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderError(f"Google Translate returned invalid JSON: {exc}") from None
            if not isinstance(body, dict):
                raise ProviderError("Google Translate returned an unexpected response")
            return body

        raise ProviderError(f"Google Translate failed after retries: {last_error}")

    @staticmethod
    def _sleep(attempt: int, retry_after: str | None) -> None:
        delay = min(2.0**attempt + random.random(), 30.0)
        if retry_after:
            try:
                delay = min(max(float(retry_after), 0.0), 60.0)
            except ValueError:
                pass
        time.sleep(delay)

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        src_code = self.code(source_lang, "google")
        tgt_code = self.code(target_lang, "google")
        payload: dict[str, Any] = {
            "q": text,
            "source": src_code,
            "target": tgt_code,
            "format": "text",
        }
        model = self.config.get("model")
        if model:
            payload["model"] = str(model)

        body = self._post(payload)
        try:
            translations = body["data"]["translations"]
            first = translations[0]
            translated = html.unescape(str(first["translatedText"]))
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "Google Translate response did not contain data.translations[0].translatedText"
            ) from exc

        extra: dict[str, Any] = {}
        detected = first.get("detectedSourceLanguage")
        if detected:
            extra["detected_source_language"] = detected
        if first.get("model"):
            extra["response_model"] = first["model"]

        return TranslationResult(
            text=translated,
            input_chars=len(text),
            output_chars=len(translated),
            extra=extra,
        )

    def close(self) -> None:
        self.session.close()
