"""Gemma 4 E2B IT, with two interchangeable runtimes for the same model.

``transformers``  The reference runtime: ``google/gemma-4-E2B-it`` in BF16
                  (about 11.4 GB of memory).
``llama_cpp``     A llama.cpp server running Google's official QAT q4_0 GGUF
                  of the same model (about 3 GB), for machines without that much
                  memory.

The runtime is chosen explicitly with ``KA_GENERATION_BACKEND``. There is no
automatic fallback.

Images are always sent to the model as pixels, never as embeddings.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from backend.core.config import Settings
from backend.core.exceptions import ModelUnavailableError
from backend.ingestion.image_loader import open_rgb

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextPart:
    text: str


@dataclass(frozen=True)
class ImagePart:
    path: Path


Part = TextPart | ImagePart


@dataclass(frozen=True)
class ChatTurn:
    role: Literal["system", "user", "assistant"]
    parts: list[Part]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.parts if isinstance(p, TextPart))


class GenerationModel(Protocol):
    def generate(self, turns: list[ChatTurn]) -> str: ...

    def status(self) -> dict[str, Any]: ...


def create_generation_model(settings: Settings) -> GenerationModel:
    if settings.generation_backend == "llama_cpp":
        return LlamaCppGemma(settings)
    return TransformersGemma(settings)


# --- Transformers ------------------------------------------------------------


def to_transformers_messages(turns: list[ChatTurn]) -> list[dict[str, Any]]:
    messages = []
    for turn in turns:
        content: list[dict[str, Any]] = []
        for part in turn.parts:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": part.text})
            else:
                content.append({"type": "image", "image": open_rgb(part.path)})
        messages.append({"role": turn.role, "content": content})
    return messages


class TransformersGemma:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self._processor: Any = None
        self._error: str | None = None
        self._lock = threading.Lock()  # one generation at a time

    def generate(self, turns: list[ChatTurn]) -> str:
        with self._lock:
            self._load()
            try:
                return self._generate(turns)
            except Exception as error:
                logger.exception("Generation failed")
                raise ModelUnavailableError(f"Generation failed: {error}") from error

    def status(self) -> dict[str, Any]:
        return {
            "backend": "transformers",
            "model_id": self.settings.generation_model_id,
            "ready": self._model is not None,  # False until the first request
            "error": self._error,
        }

    def _generate(self, turns: list[ChatTurn]) -> str:
        import torch

        inputs = self._processor.apply_chat_template(
            to_transformers_messages(turns),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self._model.device, dtype=self._model.dtype)  # casts float tensors only
        prompt_length = inputs["input_ids"].shape[-1]

        sampling: dict[str, Any] = {"do_sample": self.settings.temperature > 0}
        if sampling["do_sample"]:
            sampling.update(
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                top_k=self.settings.top_k_sampling,
            )
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, max_new_tokens=self.settings.max_new_tokens, **sampling
            )
        return self._processor.decode(output[0][prompt_length:], skip_special_tokens=True).strip()

    def _load(self) -> None:
        if self._model is not None:
            return
        model_id = self.settings.generation_model_id
        logger.info("Loading generation model %s …", model_id)
        started = time.perf_counter()
        try:
            from transformers import AutoModelForMultimodalLM, AutoProcessor

            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForMultimodalLM.from_pretrained(
                model_id,
                dtype=self.settings.generation_dtype,
                device_map=self.settings.generation_device,
            )
        except Exception as error:
            self._error = f"Could not load {model_id}: {error}"
            logger.exception("Could not load the generation model")
            raise ModelUnavailableError(self._error) from error
        self._processor, self._model = processor, model.eval()
        self._error = None
        logger.info("Generation model loaded in %.1f s", time.perf_counter() - started)


# --- llama.cpp ---------------------------------------------------------------


def image_data_uri(path: Path) -> str:
    """Re-encode the upright RGB image as PNG, whatever the original format."""
    buffer = io.BytesIO()
    open_rgb(path).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def to_openai_messages(turns: list[ChatTurn]) -> list[dict[str, Any]]:
    messages = []
    for turn in turns:
        if all(isinstance(part, TextPart) for part in turn.parts):
            messages.append({"role": turn.role, "content": turn.text})
            continue
        content = [
            {"type": "text", "text": part.text}
            if isinstance(part, TextPart)
            else {"type": "image_url", "image_url": {"url": image_data_uri(part.path)}}
            for part in turn.parts
        ]
        messages.append({"role": turn.role, "content": content})
    return messages


class LlamaCppGemma:
    """Client for ``llama-server``'s OpenAI-compatible API."""

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self.settings = settings
        self._client = httpx.Client(
            base_url=settings.llama_server_url,
            timeout=httpx.Timeout(settings.generation_timeout_s, connect=5),
            transport=transport,
        )

    def generate(self, turns: list[ChatTurn]) -> str:
        problem = self._check_server()
        if problem:
            raise ModelUnavailableError(problem)
        payload = {
            "messages": to_openai_messages(turns),
            "max_tokens": self.settings.max_new_tokens,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "top_k": self.settings.top_k_sampling,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            response = self._client.post("/v1/chat/completions", json=payload)
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as error:
            raise ModelUnavailableError(
                f"llama-server returned {error.response.status_code}: {error.response.text[:300]}"
            ) from error
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise ModelUnavailableError(f"llama-server request failed: {error!r}") from error
        if not answer or not answer.strip():
            raise ModelUnavailableError("llama-server returned an empty answer.")
        return answer.strip()

    def status(self) -> dict[str, Any]:
        problem = self._check_server()
        return {
            "backend": "llama_cpp",
            "model_id": self.settings.generation_model_id,
            "weights": f"{self.settings.gguf_repo_id}/{self.settings.gguf_model_file}",
            "server": self.settings.llama_server_url,
            "ready": problem is None,
            "error": problem,
        }

    def _check_server(self) -> str | None:
        """Confirm a server is up and is serving the configured weights."""
        try:
            response = self._client.get("/v1/models", timeout=5)
            response.raise_for_status()
            served = [str(model["id"]) for model in response.json()["data"]]
        except (httpx.HTTPError, KeyError, ValueError):
            return (
                f"No llama-server is ready at {self.settings.llama_server_url}. "
                "Start it with: python scripts/run_llama_server.py"
            )
        expected = self.settings.gguf_model_file
        if not any(name.replace("\\", "/").endswith(expected) for name in served):
            return f"llama-server is serving {served}, not {expected}."
        return None
