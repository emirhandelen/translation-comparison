"""Local Hugging Face sequence-to-sequence provider for fixed-pair models.

Designed for OPUS-MT / Marian models such as
`Helsinki-NLP/opus-mt-tc-big-ar-en` and `Helsinki-NLP/opus-mt-tc-big-tr-en`,
which translate a fixed source->target pair and do not take language tokens.
"""

from __future__ import annotations

import gc
from typing import Any

from .base import BaseProvider, ProviderConfigError, ProviderError, TranslationResult
from .nllb import dtype_load_kwargs, resolve_device, resolve_dtype


def _import_seq2seq_stack():
    try:
        import torch
        import transformers
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ProviderConfigError(
            "Local seq2seq models need optional dependencies. Install them with: "
            "pip install -e '.[local]' (torch, transformers, sentencepiece, accelerate)."
        ) from exc
    return torch, transformers, AutoModelForSeq2SeqLM, AutoTokenizer


class HFSeq2SeqProvider(BaseProvider):
    type_name = "hf_seq2seq_local"

    def __init__(self, name: str, config: dict[str, Any], languages: dict[str, Any]):
        super().__init__(name, config, languages)
        self.model_id = str(config.get("model_id") or "").strip()
        if not self.model_id:
            raise ProviderConfigError(f"Provider {name!r}: model_id is required")
        self.num_beams = int(config.get("num_beams", 4))
        self.max_new_tokens = int(config.get("max_new_tokens", 256))
        self.max_input_tokens = int(config.get("max_input_tokens", 512))
        self.supported_sources = {str(x) for x in (config.get("supported_sources") or [])}
        self.supported_targets = {str(x) for x in (config.get("supported_targets") or [])}

        torch, transformers, model_cls, tokenizer_cls = _import_seq2seq_stack()
        self._torch = torch
        self.device = resolve_device(torch, str(config.get("device", "auto")))
        self.dtype = resolve_dtype(torch, str(config.get("dtype", "auto")), self.device)

        try:
            self.tokenizer = tokenizer_cls.from_pretrained(self.model_id)
            load_kwargs = dtype_load_kwargs(transformers, self.dtype)
            # OPUS-MT / Marian checkpoints are often legacy .bin files. PyTorch
            # 2.6+ defaults to weights_only=True, which rejects them; pass
            # weights_only=False for trusted checkpoints on transformers 5+.
            try:
                transformers_major = int(str(transformers.__version__).split(".", 1)[0])
            except (AttributeError, ValueError):
                transformers_major = 4
            if transformers_major >= 5 and not bool(self.config.get("weights_only", False)):
                load_kwargs["weights_only"] = False
            try:
                self._model = model_cls.from_pretrained(self.model_id, **load_kwargs)
            except Exception as load_exc:
                if "weights_only" not in str(load_exc) or bool(
                    self.config.get("weights_only", False)
                ):
                    raise
                # transformers 5.x can still call torch.load with weights_only=True
                # for legacy .bin checkpoints. Load the trusted checkpoint manually.
                self._model = self._load_legacy_bin(model_cls, transformers)
            self._model.to(self.device)
            self._model.eval()
            generation_config = getattr(self._model, "generation_config", None)
            if generation_config is not None and hasattr(generation_config, "max_length"):
                generation_config.max_length = None
        except Exception as exc:
            raise ProviderConfigError(
                f"Could not load seq2seq model {self.model_id!r}: {type(exc).__name__}: {exc}"
            ) from exc

    def _load_legacy_bin(self, model_cls, transformers):
        """Load a single-file legacy pytorch_model.bin with weights_only=False."""
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self.model_id)
        model = model_cls.from_config(config)
        checkpoint_path = hf_hub_download(self.model_id, "pytorch_model.bin")
        state_dict = self._torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        allowed_missing = {"lm_head.weight"}  # tied to decoder embeddings in Marian
        if unexpected or set(missing) - allowed_missing:
            raise RuntimeError(
                f"checkpoint key mismatch (missing={missing}, unexpected={unexpected})"
            )
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        return model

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
        if self.supported_sources and source_lang not in self.supported_sources:
            raise ProviderError(
                f"Model {self.model_id} does not support source language {source_lang!r} "
                f"(supported: {', '.join(sorted(self.supported_sources))})"
            )
        if self.supported_targets and target_lang not in self.supported_targets:
            raise ProviderError(
                f"Model {self.model_id} does not support target language {target_lang!r} "
                f"(supported: {', '.join(sorted(self.supported_targets))})"
            )
        torch = self._torch
        try:
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            )
            input_len = int(encoded["input_ids"].shape[1])
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            generate_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
            }
            if self.num_beams > 1:
                generate_kwargs["num_beams"] = self.num_beams
            with torch.inference_mode():
                generated = self._model.generate(**encoded, **generate_kwargs)
            translated = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        except Exception as exc:
            raise ProviderError(
                f"Seq2seq inference failed for {self.model_id}: {type(exc).__name__}: {exc}"
            ) from exc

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
