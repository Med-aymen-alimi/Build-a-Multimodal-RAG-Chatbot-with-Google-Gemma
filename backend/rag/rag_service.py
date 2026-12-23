"""The chat workflow: retrieve, build the prompt, generate, attribute, store."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from backend.core.config import Settings
from backend.core.exceptions import InvalidInputError
from backend.database.metadata_store import new_id, utc_now
from backend.database.schemas import ChatMode, ChatResponse, Grounding, MessageRecord
from backend.database.vector_store import VectorStore
from backend.models.generation_model import GenerationModel
from backend.rag import prompt_builder
from backend.rag.retriever import Retriever
from backend.services.conversation_service import ConversationService

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 8000

# Fixed notices returned without calling the model.
EMPTY_KNOWLEDGE_BASE = (
    "The knowledge base is empty, so I have nothing to base an answer on. "
    "Add documents or images, or switch to General Chat."
)
NOTHING_RELEVANT = (
    f"{prompt_builder.INSUFFICIENT_ANSWER} No passage or image passed the relevance "
    "threshold. Try rephrasing, add more content, or switch to General Chat."
)


class RagService:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        generator: GenerationModel,
        conversations: ConversationService,
        vectors: VectorStore,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.generator = generator
        self.conversations = conversations
        self.vectors = vectors

    def chat(
        self,
        message: str,
        mode: ChatMode,
        conversation_id: str | None = None,
        top_k_text: int | None = None,
        top_k_images: int | None = None,
        attachment: tuple[str, bytes] | None = None,
    ) -> ChatResponse:
        started = time.perf_counter()
        question = message.strip()
        if not question:
            raise InvalidInputError("The message is empty.")
        if len(question) > MAX_MESSAGE_CHARS:
            raise InvalidInputError(f"Messages are limited to {MAX_MESSAGE_CHARS} characters.")

        previous = self.conversations.messages(conversation_id) if conversation_id else []
        history = prompt_builder.select_history(previous, mode, self.settings.history_limit)

        user_message_id = new_id()
        attachment_path = attachment_name = None
        if attachment:
            attachment_name, attachment_path = self.conversations.save_attachment(
                user_message_id, *attachment
            )

        try:
            answer, grounding, sources, used_model = self._answer(
                question, mode, history, attachment_path, top_k_text, top_k_images
            )
        except Exception:
            # Nothing is stored for a failed turn.
            if attachment_path:
                attachment_path.unlink(missing_ok=True)
            raise

        # The conversation is created only now, so failures leave no empty entry.
        conversation_id = conversation_id or self.conversations.create(question).id
        user_message = MessageRecord(
            id=user_message_id,
            conversation_id=conversation_id,
            role="user",
            content=question,
            mode=mode,
            attachment_name=attachment_name,
            attachment_path=str(attachment_path) if attachment_path else None,
            created_at=utc_now(),
        )
        assistant_message = MessageRecord(
            id=new_id(),
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            mode=mode,
            grounding=grounding,
            sources=sources,
            latency_ms=int((time.perf_counter() - started) * 1000),
            created_at=utc_now(),
        )
        self.conversations.add_turn(user_message, assistant_message)
        return ChatResponse(
            conversation_id=conversation_id,
            user_message=user_message,
            assistant_message=assistant_message,
            used_model=used_model,
        )

    def _answer(
        self,
        question: str,
        mode: ChatMode,
        history: list[MessageRecord],
        attachment: Path | None,
        top_k_text: int | None,
        top_k_images: int | None,
    ) -> tuple[str, Grounding, list, bool]:
        if mode == "general":
            prompt = prompt_builder.build_general_prompt(question, history, attachment)
            return self.generator.generate(prompt.turns), "general", [], True

        # A newly attached image is direct image understanding: no retrieval, so the
        # model cannot attribute what it sees to an unrelated source. Follow-ups
        # search the knowledge base as usual.
        items = (
            []
            if attachment
            else self.retriever.retrieve(question, top_k_text, top_k_images)
        )
        # A follow-up about an image attached earlier has no retrievable sources.
        earlier_image = any(m.attachment_path for m in history)
        if not items and attachment is None and not earlier_image:
            empty = self.vectors.count("text") + self.vectors.count("image") == 0
            notice = EMPTY_KNOWLEDGE_BASE if empty else NOTHING_RELEVANT
            return notice, "insufficient", [], False

        prompt = prompt_builder.build_rag_prompt(
            question, items, history, attachment, self.settings.max_context_chars
        )
        answer = self.generator.generate(prompt.turns)

        if prompt_builder.is_insufficient(answer):
            # One standard wording, and nothing is presented as cited.
            return prompt_builder.INSUFFICIENT_ANSWER, "insufficient", prompt.sources, True
        answer = answer.replace(prompt_builder.NOT_FOUND_MARKER, "not found in the sources")

        cited = prompt_builder.cited_labels(answer)
        sources = [s.model_copy(update={"cited": s.label in cited}) for s in prompt.sources]
        grounding: Grounding
        if any(source.cited for source in sources):
            grounding = "grounded"
        elif not sources or prompt_builder.ATTACHMENT_MARKER in answer:
            grounding = "direct_image"
        else:
            grounding = "retrieved_uncited"
        return answer, grounding, sources, True
