"""Local Hugging Face SeamlessM4T-v2 provider (text-to-text only)."""

from __future__ import annotations

import gc
from typing import Any

from .base import BaseProvider, ProviderConfigError, ProviderError, TranslationResult
from .nllb import dtype_load_kwargs, resolve_device, resolve_dtype


def _import_seamless_stack():
    try:
        import torch
        import transformers
        from transformers import AutoProcessor, SeamlessM4Tv2Model
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ProviderConfigError(
            "SeamlessM4T needs optional dependencies. Install them with: "
            "pip install -e '.[seamless]' (includes torch, torchaudio, transformers, sentencepiece)."
        ) from exc
    return torch, transformers, AutoProcessor, SeamlessM4Tv2Model


class SeamlessProvider(BaseProvider):
    type_name = "seamless_local"

    def __init__(self, name: str, config: dict[str, Any], languages: dict[str, Any]):
        super().__init__(name, config, languages)
        self.model_id = str(config.get("model_id") or "").strip()
        if not self.model_id:
            raise ProviderConfigError(f"Provider {name!r}: model_id is required")
        self.num_beams = int(config.get("num_beams", 4))
        self.max_new_tokens = int(config.get("max_new_tokens", 256))
        self.max_input_tokens = int(config.get("max_input_tokens", 512))

        torch, transformers, processor_cls, model_cls = _import_seamless_stack()
        self._torch = torch
        self.device = resolve_device(torch, str(config.get("device", "auto")))
        self.dtype = resolve_dtype(torch, str(config.get("dtype", "auto")), self.device)

        try:
            self.processor = processor_cls.from_pretrained(self.model_id)
            self._model = model_cls.from_pretrained(
                self.model_id, **dtype_load_kwargs(transformers, self.dtype)
            )
            self._model.to(self.device)
            self._model.eval()
            generation_config = getattr(self._model, "generation_config", None)
            if generation_config is not None and hasattr(generation_config, "max_length"):
                generation_config.max_length = None
        except Exception as exc:
            raise ProviderConfigError(
                f"Could not load SeamlessM4T model {self.model_id!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    @property
    def model(self) -> str:
        return self.model_id

    def cache_fingerprint(self) -> dict[str, Any]:
        return {
            "type": self.type_name,
            "model": self.model_id,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "max_input_tokens": self.max_input_tokens,
            "dtype": str(self.dtype),
        }

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        src_code = self.code(source_lang, "seamless")
        tgt_code = self.code(target_lang, "seamless")
        torch = self._torch
        try:
            inputs = self.processor(
                text=text,
                src_lang=src_code,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            )
            input_tokens = (
                int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else None
            )
            inputs = inputs.to(self.device)
            generate_kwargs: dict[str, Any] = {
                "tgt_lang": tgt_code,
                "generate_speech": False,
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
            }
            if self.num_beams > 1:
                generate_kwargs["num_beams"] = self.num_beams
            with torch.inference_mode():
                output_tokens = self._model.generate(**inputs, **generate_kwargs)
            tokens = output_tokens[0]
            if hasattr(tokens, "tolist"):
                tokens = tokens.tolist()
            if isinstance(tokens, list) and tokens and isinstance(tokens[0], list):
                tokens = tokens[0]
            translated = self.processor.decode(tokens, skip_special_tokens=True).strip()
            output_tokens_count = len(tokens) if isinstance(tokens, list) else None
        except Exception as exc:
            raise ProviderError(
                f"SeamlessM4T inference failed: {type(exc).__name__}: {exc}"
            ) from exc

        return TranslationResult(
            text=translated,
            input_chars=len(text),
            output_chars=len(translated),
            input_tokens=input_tokens,
            output_tokens=output_tokens_count,
            extra={"truncated": input_tokens is not None and input_tokens >= self.max_input_tokens},
        )

    def close(self) -> None:
        self._model = None
        self.processor = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
