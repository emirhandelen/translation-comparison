import pytest

from mtbench.config import load_config
from mtbench.providers.base import ProviderAuthError, ProviderConfigError
from mtbench.providers.google_nmt import GoogleNMTProvider
from mtbench.providers.openai_compat import OpenAICompatibleProvider

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else ("" if payload is None else str(payload))
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.closed = False

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)

    def close(self):
        self.closed = True


@pytest.fixture
def languages():
    return load_config(ROOT / "configs" / "pilot.yaml")["languages"]


def test_google_translate_success(monkeypatch, languages):
    session = FakeSession(
        [
            FakeResponse(
                payload={
                    "data": {
                        "translations": [
                            {
                                "translatedText": "It&#39;s great &amp; cheap",
                                "detectedSourceLanguage": "sw",
                            }
                        ]
                    }
                }
            )
        ]
    )
    monkeypatch.setenv("GOOGLE_TRANSLATE_API_KEY", "secret-key")
    monkeypatch.setattr("mtbench.providers.google_nmt.requests.Session", lambda: session)
    provider = GoogleNMTProvider(
        "google_nmt",
        {"type": "google_nmt", "model": "nmt", "api_key_env": "GOOGLE_TRANSLATE_API_KEY"},
        languages,
    )
    result = provider.translate("Ni nzuri na ni rahisi", "sw", "en")
    assert result.text == "It's great & cheap"
    assert result.input_chars == len("Ni nzuri na ni rahisi")
    assert result.output_chars == len("It's great & cheap")
    assert result.extra["detected_source_language"] == "sw"
    url, kwargs = session.calls[0]
    assert url == "https://translation.googleapis.com/language/translate/v2"
    assert kwargs["params"] == {"key": "secret-key"}
    assert kwargs["json"] == {
        "q": "Ni nzuri na ni rahisi",
        "source": "sw",
        "target": "en",
        "format": "text",
        "model": "nmt",
    }
    provider.close()
    assert session.closed is True


def test_google_missing_key(monkeypatch, languages):
    monkeypatch.delenv("GOOGLE_TRANSLATE_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError, match="GOOGLE_TRANSLATE_API_KEY"):
        GoogleNMTProvider("google_nmt", {"type": "google_nmt"}, languages)


def test_google_retries_429_then_succeeds(monkeypatch, languages):
    session = FakeSession(
        [
            FakeResponse(status_code=429, payload={"error": {"message": "quota"}}),
            FakeResponse(payload={"data": {"translations": [{"translatedText": "Hello"}]}}),
        ]
    )
    monkeypatch.setenv("GOOGLE_TRANSLATE_API_KEY", "secret-key")
    monkeypatch.setattr("mtbench.providers.google_nmt.requests.Session", lambda: session)
    monkeypatch.setattr("mtbench.providers.google_nmt.time.sleep", lambda _: None)
    provider = GoogleNMTProvider(
        "google_nmt", {"type": "google_nmt", "max_retries": 2, "timeout_s": 1}, languages
    )
    result = provider.translate("Habari", "sw", "en")
    assert result.text == "Hello"
    assert len(session.calls) == 2


def test_google_auth_error_is_fatal(monkeypatch, languages):
    session = FakeSession(
        [FakeResponse(status_code=403, payload={"error": {"message": "API key not valid: secret-key"}})]
    )
    monkeypatch.setenv("GOOGLE_TRANSLATE_API_KEY", "secret-key")
    monkeypatch.setattr("mtbench.providers.google_nmt.requests.Session", lambda: session)
    provider = GoogleNMTProvider(
        "google_nmt", {"type": "google_nmt", "max_retries": 0}, languages
    )
    with pytest.raises(ProviderAuthError) as exc_info:
        provider.translate("Habari", "sw", "en")
    assert "secret-key" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_google_http_error_does_not_leak_key(monkeypatch, languages):
    session = FakeSession(
        [FakeResponse(status_code=400, payload={"error": {"message": "bad request"}})]
    )
    monkeypatch.setenv("GOOGLE_TRANSLATE_API_KEY", "secret-key")
    monkeypatch.setattr("mtbench.providers.google_nmt.requests.Session", lambda: session)
    provider = GoogleNMTProvider(
        "google_nmt", {"type": "google_nmt", "max_retries": 0}, languages
    )
    with pytest.raises(Exception, match="HTTP 400"):
        provider.translate("Habari", "sw", "en")


def test_openai_compatible_success(monkeypatch, languages):
    session = FakeSession(
        [
            FakeResponse(
                payload={
                    "choices": [
                        {"message": {"content": "  I want to buy this  "}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 6},
                }
            )
        ]
    )
    monkeypatch.setattr("mtbench.providers.openai_compat.requests.Session", lambda: session)
    config = {
        "type": "openai_compatible",
        "base_url": "http://localhost:8000/v1",
        "model": "Qwen/Qwen3-8B",
        "temperature": 0.0,
        "max_tokens": 128,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    provider = OpenAICompatibleProvider("qwen3_8b", config, languages)
    result = provider.translate("أريد شراء هذا", "ar", "en")
    assert result.text == "I want to buy this"
    assert result.input_tokens == 20
    assert result.output_tokens == 6
    assert result.extra["finish_reason"] == "stop"
    url, kwargs = session.calls[0]
    assert url == "http://localhost:8000/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer EMPTY"
    payload = kwargs["json"]
    assert payload["model"] == "Qwen/Qwen3-8B"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 128
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "English" in payload["messages"][0]["content"]
    assert "أريد شراء هذا" in payload["messages"][0]["content"]


def test_openai_compatible_retries_and_auth(monkeypatch, languages):
    session = FakeSession(
        [
            FakeResponse(status_code=503, payload={"error": {"message": "loading"}}),
            FakeResponse(
                payload={
                    "choices": [{"message": {"content": "Hello"}}],
                    "usage": {},
                }
            ),
        ]
    )
    monkeypatch.setattr("mtbench.providers.openai_compat.requests.Session", lambda: session)
    monkeypatch.setattr("mtbench.providers.openai_compat.time.sleep", lambda _: None)
    provider = OpenAICompatibleProvider(
        "qwen",
        {"type": "openai_compatible", "base_url": "http://localhost:8000/v1", "model": "m", "max_retries": 2},
        languages,
    )
    assert provider.translate("Habari", "sw", "en").text == "Hello"
    assert len(session.calls) == 2

    session2 = FakeSession([FakeResponse(status_code=401, payload={"error": {"message": "bad key"}})])
    monkeypatch.setattr("mtbench.providers.openai_compat.requests.Session", lambda: session2)
    provider2 = OpenAICompatibleProvider(
        "qwen",
        {"type": "openai_compatible", "base_url": "http://localhost:8000/v1", "model": "m", "max_retries": 0},
        languages,
    )
    with pytest.raises(ProviderAuthError):
        provider2.translate("Habari", "sw", "en")


def test_openai_compatible_invalid_prompt_template(languages):
    with pytest.raises(ProviderConfigError, match="prompt template"):
        OpenAICompatibleProvider(
            "qwen",
            {
                "type": "openai_compatible",
                "base_url": "http://localhost:8000/v1",
                "model": "m",
                "prompt": "Translate {unknown_field}",
            },
            languages,
        )


def test_openai_compatible_empty_content_is_error(monkeypatch, languages):
    session = FakeSession(
        [FakeResponse(payload={"choices": [{"message": {"content": "   "}}], "usage": {}})]
    )
    monkeypatch.setattr("mtbench.providers.openai_compat.requests.Session", lambda: session)
    provider = OpenAICompatibleProvider(
        "qwen",
        {"type": "openai_compatible", "base_url": "http://localhost:8000/v1", "model": "m", "max_retries": 0},
        languages,
    )
    with pytest.raises(Exception, match="empty translation"):
        provider.translate("Habari", "sw", "en")


def test_nllb_device_helpers():
    torch = pytest.importorskip("torch")
    from mtbench.providers.nllb import resolve_device, resolve_dtype

    assert resolve_device(torch, "cpu").type == "cpu"
    assert resolve_dtype(torch, "float32", torch.device("cpu")) == torch.float32
    assert resolve_dtype(torch, "auto", torch.device("cpu")) == torch.float32
    with pytest.raises(ProviderConfigError):
        resolve_device(torch, "cuda")
    with pytest.raises(ProviderConfigError):
        resolve_dtype(torch, "int8", torch.device("cpu"))


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def to(self, device):
        return self

    def __getitem__(self, index):
        return self

    def tolist(self):
        return [1, 2, 3]


class FakeTorch:
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    class cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def empty_cache():
            pass

    class backends:
        class mps:
            @staticmethod
            def is_available():
                return False

    class device:
        def __init__(self, name):
            self.type = name

    @staticmethod
    def inference_mode():
        import contextlib

        return contextlib.nullcontext()


def test_dtype_load_kwargs():
    from mtbench.providers.nllb import dtype_load_kwargs

    class T4:
        __version__ = "4.51.3"

    class T5:
        __version__ = "5.27.1"

    assert dtype_load_kwargs(T4(), "x") == {"torch_dtype": "x"}
    assert dtype_load_kwargs(T5(), "x") == {"dtype": "x"}


def test_nllb_provider_with_fake_stack(monkeypatch, languages):
    from mtbench.providers import nllb as nllb_module

    calls = {}

    class FakeTokenizer:
        unk_token_id = 0

        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, text, return_tensors, truncation, max_length):
            calls["tokenizer"] = {
                "src_lang": self.src_lang,
                "text": text,
                "max_length": max_length,
            }
            return {"input_ids": FakeTensor((1, 5)), "attention_mask": FakeTensor((1, 5))}

        def convert_tokens_to_ids(self, code):
            calls["target_code"] = code
            return 42

        def batch_decode(self, generated, skip_special_tokens):
            return ["Hello"]

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["load_kwargs"] = kwargs
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls["generate_kwargs"] = kwargs
            return FakeTensor((1, 7))

    class FakeTransformers:
        __version__ = "5.27.1"

    def fake_import():
        return FakeTorch, FakeTransformers, FakeModel, FakeTokenizer

    monkeypatch.setattr(nllb_module, "_import_local_stack", fake_import)
    provider = nllb_module.NLLBProvider(
        "nllb_600m",
        {"type": "nllb_local", "model_id": "fake-nllb", "num_beams": 4, "device": "cpu", "dtype": "float32"},
        languages,
    )
    assert provider.model == "fake-nllb"
    assert calls["load_kwargs"] == {"dtype": "float32"}
    result = provider.translate("Habari yako", "sw", "en")
    assert result.text == "Hello"
    assert result.input_tokens == 5
    assert result.output_tokens == 6
    assert calls["tokenizer"]["src_lang"] == "swh_Latn"
    assert calls["target_code"] == "eng_Latn"
    assert calls["generate_kwargs"]["forced_bos_token_id"] == 42
    assert calls["generate_kwargs"]["num_beams"] == 4
    assert calls["generate_kwargs"]["do_sample"] is False
    provider.close()
    assert provider._model is None


def test_hf_seq2seq_provider_with_fake_stack(monkeypatch, languages):
    from mtbench.providers import hf_seq2seq as seq2seq_module

    calls = {}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, text, return_tensors, truncation, max_length):
            calls["tokenizer"] = {"text": text, "max_length": max_length}
            return {"input_ids": FakeTensor((1, 6)), "attention_mask": FakeTensor((1, 6))}

        def batch_decode(self, generated, skip_special_tokens):
            return ["Hello"]

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["load_kwargs"] = kwargs
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls["generate_kwargs"] = kwargs
            return FakeTensor((1, 8))

    class FakeTransformers:
        __version__ = "5.27.1"

    monkeypatch.setattr(
        seq2seq_module,
        "_import_seq2seq_stack",
        lambda: (FakeTorch, FakeTransformers, FakeModel, FakeTokenizer),
    )
    provider = seq2seq_module.HFSeq2SeqProvider(
        "opus_mt_ar_en",
        {
            "type": "hf_seq2seq_local",
            "model_id": "fake-opus",
            "supported_sources": ["ar"],
            "supported_targets": ["en"],
            "device": "cpu",
            "dtype": "float32",
        },
        languages,
    )
    assert provider.model == "fake-opus"
    assert calls["load_kwargs"] == {"dtype": "float32", "weights_only": False}
    result = provider.translate("أريد شراء هذا", "ar", "en")
    assert result.text == "Hello"
    assert result.input_tokens == 6
    assert result.output_tokens == 7
    assert calls["generate_kwargs"]["num_beams"] == 4
    assert calls["generate_kwargs"]["do_sample"] is False
    with pytest.raises(Exception, match="does not support source language"):
        provider.translate("Habari", "sw", "en")
    provider.close()
    assert provider._model is None


def test_openai_compatible_translategemma_message_format(monkeypatch, languages):
    session = FakeSession(
        [
            FakeResponse(
                payload={
                    "choices": [{"message": {"content": "Hello"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                }
            )
        ]
    )
    monkeypatch.setattr("mtbench.providers.openai_compat.requests.Session", lambda: session)
    provider = OpenAICompatibleProvider(
        "translategemma_27b",
        {
            "type": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "model": "google/translategemma-27b-it",
            "message_format": "translategemma",
            "max_retries": 0,
        },
        languages,
    )
    result = provider.translate("Habari yako", "sw", "en")
    assert result.text == "Hello"
    payload = session.calls[0][1]["json"]
    assert payload["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": "sw",
                    "target_lang_code": "en",
                    "text": "Habari yako",
                }
            ],
        }
    ]


def test_openai_compatible_prompt_language_names(monkeypatch, languages):
    session = FakeSession(
        [
            FakeResponse(
                payload={
                    "choices": [{"message": {"content": "Hello"}}],
                    "usage": {},
                }
            )
        ]
    )
    monkeypatch.setattr("mtbench.providers.openai_compat.requests.Session", lambda: session)
    provider = OpenAICompatibleProvider(
        "index_translate_9b",
        {
            "type": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "model": "IndexTeam/Index-Translate-9B",
            "prompt": "请将以下{source_language}文本翻译为{target_language}：\n\n{source_text}",
            "language_names": {"sw": "斯瓦希里语", "en": "英语"},
            "max_retries": 0,
        },
        languages,
    )
    assert provider.translate("Habari yako", "sw", "en").text == "Hello"
    content = session.calls[0][1]["json"]["messages"][0]["content"]
    assert "斯瓦希里语" in content
    assert "英语" in content
    assert "Habari yako" in content


def test_seamless_provider_with_fake_stack(monkeypatch, languages):
    from mtbench.providers import seamless as seamless_module

    calls = {}

    class FakeBatch(dict):
        def to(self, device):
            return self

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id):
            return cls()

        def __call__(self, text, src_lang, return_tensors, truncation, max_length):
            calls["processor"] = {"text": text, "src_lang": src_lang, "max_length": max_length}
            return FakeBatch({"input_ids": FakeTensor((1, 4))})

        def decode(self, tokens, skip_special_tokens):
            calls["decoded_tokens"] = tokens
            return "Hello"

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["load_kwargs"] = kwargs
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls["generate_kwargs"] = kwargs
            return FakeTensor((1, 3))

    class FakeTransformers:
        __version__ = "5.27.1"

    monkeypatch.setattr(
        seamless_module,
        "_import_seamless_stack",
        lambda: (FakeTorch, FakeTransformers, FakeProcessor, FakeModel),
    )
    provider = seamless_module.SeamlessProvider(
        "seamless_v2",
        {"type": "seamless_local", "model_id": "fake-seamless", "device": "cpu", "dtype": "float32"},
        languages,
    )
    assert provider.model == "fake-seamless"
    assert calls["load_kwargs"] == {"dtype": "float32"}
    result = provider.translate("Habari yako", "sw", "en")
    assert result.text == "Hello"
    assert result.input_tokens == 4
    assert calls["processor"]["src_lang"] == "swh"
    assert calls["generate_kwargs"]["tgt_lang"] == "eng"
    assert calls["generate_kwargs"]["generate_speech"] is False
    provider.close()
    assert provider._model is None
