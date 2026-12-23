"""Smoke tests with the real weights. Run with:  pytest -m models

They need the downloaded models, and for the llama_cpp backend a running
llama-server.
"""

from pathlib import Path

import pytest
from PIL import Image

from backend.core.config import get_settings
from backend.models.embedding_model import EmbeddingGemmaModel
from backend.models.generation_model import (
    ChatTurn,
    ImagePart,
    TextPart,
    create_generation_model,
)

pytestmark = pytest.mark.models

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # the vectors are normalized


@pytest.fixture(scope="module")
def embedder() -> EmbeddingGemmaModel:
    return EmbeddingGemmaModel(get_settings())


def test_text_to_text_ranking(embedder):
    query = embedder.embed_query("How long does the battery last?")
    related, unrelated = embedder.embed_documents(
        [("Guide", "A full battery runs for 6.5 hours."), ("Recipe", "Whisk the eggs and sugar.")]
    )
    assert len(query) == get_settings().embedding_dim
    assert cosine(query, query) == pytest.approx(1.0, abs=1e-3)
    assert cosine(query, related) > cosine(query, unrelated)


def test_text_to_image_ranking(embedder):
    images = [
        Image.open(SAMPLES / name).convert("RGB")
        for name in ("leafnet_architecture.png", "harvest_chart.png")
    ]
    network, chart = embedder.embed_images(images)

    query = embedder.embed_query("neural network architecture diagram")
    assert cosine(query, network) > cosine(query, chart)
    query = embedder.embed_query("bar chart of the tomato harvest")
    assert cosine(query, chart) > cosine(query, network)


def test_gemma_reads_an_image():
    generator = create_generation_model(get_settings())
    turns = [
        ChatTurn(
            "user",
            [
                ImagePart(SAMPLES / "harvest_chart.png"),
                TextPart("In this chart, what is the value for June? Reply with the number."),
            ],
        )
    ]
    assert "390" in generator.generate(turns)
