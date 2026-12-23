"""How the model wrappers call the libraries (no weights are loaded)."""

import base64
import json
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from backend.core.exceptions import ModelUnavailableError
from backend.models.embedding_model import EmbeddingGemmaModel
from backend.models.generation_model import (
    ChatTurn,
    ImagePart,
    LlamaCppGemma,
    TextPart,
    to_openai_messages,
    to_transformers_messages,
)


class RecordingSentenceTransformer:
    instances: list["RecordingSentenceTransformer"] = []

    def __init__(self, model_id, **kwargs):
        self.model_id, self.init_kwargs, self.calls = model_id, kwargs, []
        type(self).instances.append(self)

    def encode(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        return np.zeros((len(inputs), kwargs["truncate_dim"] or 768))


@pytest.fixture
def sentence_transformers(monkeypatch):
    RecordingSentenceTransformer.instances = []
    module = SimpleNamespace(SentenceTransformer=RecordingSentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return RecordingSentenceTransformer


def test_embedding_input_formats(settings, sentence_transformers):
    model = EmbeddingGemmaModel(settings)
    image = Image.new("RGB", (4, 4))

    model.embed_query("what?")
    model.embed_documents([("Guide", "Body"), ("", "Other")])
    model.embed_images([image])

    [instance] = sentence_transformers.instances  # loaded once
    assert instance.model_id == "google/embeddinggemma-2"
    assert instance.init_kwargs["config_kwargs"] == {"audio_config": None}
    query, documents, images = instance.calls
    assert query[1]["prompt_name"] == "SearchQuery"
    assert documents[0] == ["title: Guide | text: Body", "title: none | text: Other"]
    assert documents[1]["prompt_name"] is None
    assert images[0] == [{"image": image}] and images[1]["prompt_name"] is None


def test_embedding_truncation(settings, sentence_transformers):
    model = EmbeddingGemmaModel(settings.model_copy(update={"embedding_dim": 256}))
    assert len(model.embed_query("q")) == 256


def test_embedding_load_failure_is_reported_not_hidden(settings, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("no weights")

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=broken)
    )
    model = EmbeddingGemmaModel(settings)

    with pytest.raises(ModelUnavailableError, match="no weights"):
        model.embed_query("q")
    assert "no weights" in model.status()["error"]


def turns(tmp_path) -> list[ChatTurn]:
    path = tmp_path / "p.webp"
    Image.new("RGB", (8, 8), "red").save(path)
    return [
        ChatTurn("system", [TextPart("rules")]),
        ChatTurn("user", [ImagePart(path), TextPart("describe")]),
    ]


def test_message_conversion_sends_pixels(tmp_path):
    hf = to_transformers_messages(turns(tmp_path))
    assert hf[1]["content"][0]["type"] == "image"
    assert hf[1]["content"][0]["image"].size == (8, 8)

    openai = to_openai_messages(turns(tmp_path))
    assert openai[0] == {"role": "system", "content": "rules"}
    uri = openai[1]["content"][0]["image_url"]["url"]
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]).startswith(b"\x89PNG")


def llama(settings, served: str, requests: list) -> LlamaCppGemma:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": served}]})
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hi "}}]})

    return LlamaCppGemma(settings, transport=httpx.MockTransport(handle))


def test_llama_cpp_request(settings):
    requests: list = []
    model = llama(settings, settings.gguf_model_file, requests)

    assert model.generate([ChatTurn("user", [TextPart("hello")])]) == "Hi"
    assert requests[0]["messages"] == [{"role": "user", "content": "hello"}]
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests[0]["max_tokens"] == settings.max_new_tokens


def test_llama_cpp_refuses_a_different_model(settings):
    requests: list = []
    model = llama(settings, "some-other-model.gguf", requests)

    with pytest.raises(ModelUnavailableError, match="not gemma-4"):
        model.generate([ChatTurn("user", [TextPart("hello")])])
    assert requests == []


def test_llama_cpp_server_down(settings):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    model = LlamaCppGemma(settings, transport=httpx.MockTransport(refuse))
    assert model.status()["ready"] is False
    with pytest.raises(ModelUnavailableError, match="run_llama_server"):
        model.generate([ChatTurn("user", [TextPart("hello")])])
