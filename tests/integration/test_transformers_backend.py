"""The Transformers runtime, without its 10 GB of weights.

Uses the real Gemma 4 processor, tokenizer and configuration (about 32 MB) with
a tiny, randomly initialised network. This checks that our calls into
``transformers`` are valid: chat template, image blocks, dtypes, ``generate``
and decoding. It says nothing about answer quality.

Run with:  pytest -m models -k transformers
"""

from pathlib import Path

import pytest

from backend.core.config import get_settings
from backend.models.generation_model import ChatTurn, ImagePart, TextPart, TransformersGemma

pytestmark = pytest.mark.models

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


def tiny_config(model_id: str):
    """The real configuration with the network shrunk to almost nothing."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id)
    text = config.text_config
    text.num_hidden_layers = 2
    text.layer_types = ["sliding_attention", "full_attention"]
    text.hidden_size = 64
    text.intermediate_size = 128
    text.num_attention_heads = 2
    text.num_key_value_heads = 1
    text.head_dim = text.global_head_dim = 32
    text.hidden_size_per_layer_input = 16
    text.num_kv_shared_layers = 0
    vision = config.vision_config
    vision.num_hidden_layers = 1
    vision.hidden_size = 64
    vision.intermediate_size = 128
    vision.num_attention_heads = vision.num_key_value_heads = 2
    vision.head_dim = vision.global_head_dim = 32
    config.audio_config = None
    return config


def test_transformers_backend_runs_text_and_image_turns():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    settings = get_settings().model_copy(update={"max_new_tokens": 16})
    snapshot_download(settings.generation_model_id, ignore_patterns=["*.safetensors"])
    torch.manual_seed(0)

    backend = TransformersGemma(settings)
    backend._processor = AutoProcessor.from_pretrained(settings.generation_model_id)
    backend._model = AutoModelForMultimodalLM.from_config(
        tiny_config(settings.generation_model_id), dtype=torch.bfloat16
    ).eval()

    turns = [
        ChatTurn("system", [TextPart("Answer briefly.")]),
        ChatTurn("user", [TextPart("Hello")]),
        ChatTurn("assistant", [TextPart("Hi.")]),
        ChatTurn("user", [ImagePart(SAMPLES / "harvest_chart.png"), TextPart("What is this?")]),
    ]
    # The output of a random network is meaningless; reaching it is the point.
    assert isinstance(backend.generate(turns), str)
    assert backend.status()["ready"] is True
