"""Test doubles and fixtures.

The doubles stand in for the two Gemma models so that the rest of the system
(extraction, storage, retrieval, prompting, API) is tested quickly and
deterministically. They exist only in tests; the application has no fake mode.
"""

from __future__ import annotations

from backend.core.config import Settings, get_settings

# Must happen before any test module imports a library that reads HF_HOME.
get_settings()

import hashlib  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend.core.exceptions import ModelUnavailableError
from backend.main import create_app

DIMENSION = 768
_COLOURS = {(255, 0, 0): "red", (0, 128, 0): "green", (0, 0, 255): "blue"}


def bag_of_words(text: str) -> list[float]:
    vector = [0.0] * DIMENSION
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big") % DIMENSION
        vector[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class FakeEmbedder:
    """Word-overlap embeddings. A solid-colour image embeds as its colour name."""

    def __init__(self) -> None:
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            raise ModelUnavailableError("embedding model is unavailable (test)")

    def embed_query(self, text: str) -> list[float]:
        self._check()
        return bag_of_words(text)

    def embed_documents(self, documents: list[tuple[str, str]]) -> list[list[float]]:
        self._check()
        return [bag_of_words(text) for _, text in documents]

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        self._check()
        return [bag_of_words(_COLOURS.get(image.getpixel((0, 0)), "picture")) for image in images]

    def status(self) -> dict:
        return {"model_id": "fake-embedder", "loaded": True, "error": None}


class FakeGenerator:
    """Records the prompt it was given and returns a scripted answer."""

    def __init__(self) -> None:
        self.answer = "The answer is in the first source [1]."
        self.calls: list[list] = []
        self.fail = False

    def generate(self, turns: list) -> str:
        if self.fail:
            raise ModelUnavailableError("generation model is unavailable (test)")
        self.calls.append(turns)
        return self.answer

    def status(self) -> dict:
        return {"model_id": "fake-generator", "backend": "test", "ready": True, "error": None}


def png_bytes(colour: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        chunk_size=200,
        chunk_overlap=40,
        text_score_threshold=0.2,
        image_score_threshold=0.2,
        max_upload_mb=1,
        log_level="WARNING",
    )


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def app(settings, embedder, generator):
    return create_app(settings, embedder=embedder, generator=generator)


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def container(app):
    return app.state.container
