"""Provider for Hugging Face LLMs served behind an OpenAI-compatible endpoint.

Works with vLLM, SGLang, llama.cpp server, Ollama's OpenAI-compatible API, etc.
The harness never downloads LLM weights itself; run the server on your GPU.
"""

from __future__ import annotations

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

DEFAULT_PROMPT = """Translate the message below into {target_language}.
Preserve the meaning, tone, names, numbers, hashtags, mentions, URLs and emojis.
Output only the translation with no explanation, quotes or notes.

Message:
{source_text}"""

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatibleProvider(BaseProvider):
    type_name = "openai_compatible"

    def __init__(self, name: str, config: dict[str, Any], languages: dict[str, Any]):
        super().__init__(name, config, languages)
        base_url = str(config.get("base_url") or "").rstrip("/")
        if not base_url:
            raise ProviderConfigError(f"Provider {name!r}: base_url is required")
        self.endpoint = (
            base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        )
        self.model_id = str(config.get("model") or "").strip()
        if not self.model_id:
            raise ProviderConfigError(f"Provider {name!r}: model is required")
        env_name = str(config.get("api_key_env") or "LOCAL_LLM_API_KEY")
        self._api_key = os.environ.get(env_name) or str(config.get("api_key_default") or "EMPTY")
        self.prompt_template = str(config.get("prompt") or DEFAULT_PROMPT)
        self.message_format = str(config.get("message_format") or "text").lower()
        if self.message_format not in {"text", "translategemma"}:
            raise ProviderConfigError(
                f"Provider {name!r}: unsupported message_format {self.message_format!r}; "
                "use 'text' or 'translategemma'"
            )
        self.language_names = {
            str(key): str(value) for key, value in (config.get("language_names") or {}).items()
        }
        # Validate the template early so a typo fails before any model calls.
        if self.message_format == "text":
            try:
                self.prompt_template.format(
                    target_language="English", source_language="Swahili", source_text="Habari"
                )
            except (KeyError, IndexError, ValueError) as exc:
                raise ProviderConfigError(
                    f"Provider {name!r}: invalid prompt template: {exc}"
                ) from exc
        self.temperature = float(config.get("temperature", 0.0))
        self.max_tokens = int(config.get("max_tokens", 512))
        self.timeout_s = float(config.get("timeout_s", 120))
        self.max_retries = int(config.get("max_retries", 2))
        self.extra_body = dict(config.get("extra_body") or {})
        self.session = requests.Session()

    @property
    def model(self) -> str:
        return self.model_id

    def cache_fingerprint(self) -> dict[str, Any]:
        return {
            "type": self.type_name,
            "model": self.model_id,
            "prompt": self.prompt_template,
            "message_format": self.message_format,
            "language_names": self.language_names,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
        }

    def _prompt_language_name(self, lang: str) -> str:
        return self.language_names.get(lang) or self.language_name(lang)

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
                elif payload.get("message"):
                    message = str(payload["message"])
        except ValueError:
            message = response.text[:500]
        if not message:
            message = response.text[:500]
        message = message.replace(self._api_key, "***")
        return " ".join(message.split())[:500]

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    self.endpoint, headers=headers, json=payload, timeout=self.timeout_s
                )
            except requests.RequestException as exc:
                last_error = type(exc).__name__
                if attempt < self.max_retries:
                    self._sleep(attempt, None)
                    continue
                raise ProviderError(f"LLM endpoint request failed: {last_error}") from None

            if response.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                self._sleep(attempt, response.headers.get("Retry-After"))
                last_error = f"HTTP {response.status_code}"
                continue
            if response.status_code >= 400:
                message = self._error_message(response)
                if response.status_code in (401, 403):
                    raise ProviderAuthError(
                        f"LLM endpoint rejected the credentials (HTTP {response.status_code}): {message}"
                    )
                raise ProviderError(f"LLM endpoint HTTP {response.status_code}: {message}")
            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderError(f"LLM endpoint returned invalid JSON: {exc}") from None
            if not isinstance(body, dict):
                raise ProviderError("LLM endpoint returned an unexpected response")
            return body

        raise ProviderError(f"LLM endpoint failed after retries: {last_error}")

    @staticmethod
    def _sleep(attempt: int, retry_after: str | None) -> None:
        delay = min(2.0**attempt + random.random(), 30.0)
        if retry_after:
            try:
                delay = min(max(float(retry_after), 0.0), 60.0)
            except ValueError:
                pass
        time.sleep(delay)

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return ""

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        if self.message_format == "translategemma":
            # TranslateGemma expects a structured content list with language codes.
            src_code = self.code(source_lang, "translategemma")
            tgt_code = self.code(target_lang, "translategemma")
            messages: list[dict[str, Any]] = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": src_code,
                            "target_lang_code": tgt_code,
                            "text": text,
                        }
                    ],
                }
            ]
        else:
            prompt = self.prompt_template.format(
                target_language=self._prompt_language_name(target_lang),
                source_language=self._prompt_language_name(source_lang),
                source_text=text,
            )
            messages = [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        payload.update(self.extra_body)
        body = self._post(payload)
        try:
            choice = body["choices"][0]
            message = choice["message"]
            translated = self._content_to_text(message.get("content")).strip()
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError("LLM endpoint response did not contain choices[0].message.content") from exc
        if not translated:
            raise ProviderError("LLM endpoint returned an empty translation")

        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        extra: dict[str, Any] = {}
        if finish_reason:
            extra["finish_reason"] = finish_reason
        return TranslationResult(
            text=translated,
            input_chars=len(text),
            output_chars=len(translated),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            extra=extra,
        )

    def close(self) -> None:
        self.session.close()
