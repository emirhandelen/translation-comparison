"""Local Hugging Face NLLB-200 provider (transformers, no pipeline dependency)."""

from __future__ import annotations

import gc
from typing import Any

from .base import BaseProvider, ProviderConfigError, ProviderError, TranslationResult


def _import_local_stack():
    try:
        import torch
        import transformers
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ProviderConfigError(
            "NLLB needs optional dependencies. Install them with: "
            "pip install -e '.[local]' (or install torch, transformers, sentencepiece, accelerate)."
        ) from exc
    return torch, transformers, AutoModelForSeq2SeqLM, AutoTokenizer


def dtype_load_kwargs(transformers_module, dtype) -> dict[str, Any]:
    """transformers 5 renamed torch_dtype to dtype; support both."""
    try:
        major = int(str(transformers_module.__version__).split(".", 1)[0])
    except (AttributeError, ValueError):
        major = 4
    if major >= 5:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def resolve_device(torch, requested: str):
    requested = (requested or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ProviderConfigError("device='cuda' requested but CUDA is not available")
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ProviderConfigError("device='mps' requested but MPS is not available")
    if requested not in {"cpu", "cuda", "mps"}:
        raise ProviderConfigError(f"Unsupported device {requested!r}; use auto|cpu|cuda|mps")
    return torch.device(requested)


def resolve_dtype(torch, requested: str, device):
    requested = (requested or "auto").lower()
    if requested == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if requested not in mapping:
        raise ProviderConfigError(
            f"Unsupported dtype {requested!r}; use auto|float32|float16|bfloat16"
        )
    return mapping[requested]


class NLLBProvider(BaseProvider):
    type_name = "nllb_local"

    def __init__(self, name: str, config: dict[str, Any], languages: dict[str, Any]):
        super().__init__(name, config, languages)
        self.model_id = str(config.get("model_id") or "").strip()
        if not self.model_id:
            raise ProviderConfigError(f"Provider {name!r}: model_id is required")
        self.num_beams = int(config.get("num_beams", 4))
        self.max_new_tokens = int(config.get("max_new_tokens", 256))
        self.max_input_tokens = int(config.get("max_input_tokens", 512))

        torch, transformers, model_cls, tokenizer_cls = _import_local_stack()
        self._torch = torch
        self.device = resolve_device(torch, str(config.get("device", "auto")))
        self.dtype = resolve_dtype(torch, str(config.get("dtype", "auto")), self.device)

        try:
            self.tokenizer = tokenizer_cls.from_pretrained(self.model_id)
            self._model = model_cls.from_pretrained(
                self.model_id, **dtype_load_kwargs(transformers, self.dtype)
            )
            self._model.to(self.device)
            self._model.eval()
            # NLLB's generation_config sets max_length=200; we use max_new_tokens
            # instead, and clearing it avoids a noisy transformers warning.
            generation_config = getattr(self._model, "generation_config", None)
            if generation_config is not None and hasattr(generation_config, "max_length"):
                generation_config.max_length = None
        except Exception as exc:
            raise ProviderConfigError(
                f"Could not load NLLB model {self.model_id!r}: {type(exc).__name__}: {exc}"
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
        src_code = self.code(source_lang, "nllb")
        tgt_code = self.code(target_lang, "nllb")
        torch = self._torch
        try:
            self.tokenizer.src_lang = src_code
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            )
            input_len = int(encoded["input_ids"].shape[1])
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            forced_bos = self.tokenizer.convert_tokens_to_ids(tgt_code)
            if forced_bos is None or forced_bos == getattr(self.tokenizer, "unk_token_id", None):
                raise ProviderError(f"Unknown NLLB target language code: {tgt_code!r}")
            generate_kwargs: dict[str, Any] = {
                "forced_bos_token_id": forced_bos,
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
            }
            if self.num_beams > 1:
                generate_kwargs["num_beams"] = self.num_beams
            with torch.inference_mode():
                generated = self._model.generate(**encoded, **generate_kwargs)
            translated = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"NLLB inference failed: {type(exc).__name__}: {exc}") from exc

        output_tokens = max(0, int(generated.shape[1]) - 1)
        return TranslationResult(
            text=translated,
            input_chars=len(text),
            output_chars=len(translated),
            input_tokens=input_len,
            output_tokens=output_tokens,
            extra={"truncated": input_len >= self.max_input_tokens},
        )

    def close(self) -> None:
        self._model = None
        self.tokenizer = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
