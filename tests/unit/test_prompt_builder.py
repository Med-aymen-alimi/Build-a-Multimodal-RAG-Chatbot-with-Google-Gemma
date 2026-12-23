"""RAG prompt construction and citation parsing."""

from pathlib import Path

import pytest

from backend.database.metadata_store import utc_now
from backend.database.schemas import MessageRecord
from backend.models.generation_model import ImagePart, TextPart
from backend.rag import prompt_builder
from backend.rag.retriever import RetrievedItem


def passage(text: str, page: int | None = 2) -> RetrievedItem:
    return RetrievedItem(
        modality="text", score=0.8, source_id="d", filename="guide.pdf", title="guide",
        kind="file", chunk_id="c", chunk_index=0, page_number=page, text=text,
    )


def picture(path: Path) -> RetrievedItem:
    return RetrievedItem(
        modality="image", score=0.4, source_id="i", filename="net.png", title="net",
        kind="image", image_path=path,
    )


def message(role: str, content: str, mode: str = "knowledge", i: int = 0) -> MessageRecord:
    return MessageRecord(
        id=f"{role}{i}", conversation_id="c", role=role, content=content, mode=mode,
        created_at=utc_now(),
    )


def text_of(turn) -> str:
    return "\n".join(p.text for p in turn.parts if isinstance(p, TextPart))


def test_sources_are_numbered_and_carry_page_references(tmp_path):
    prompt = prompt_builder.build_rag_prompt(
        "What is it?", [passage("The pump is blue."), picture(tmp_path / "net.png")], [], None, 8000
    )
    system, user = prompt.turns[0], prompt.turns[-1]

    assert "only the numbered sources" in text_of(system)
    assert "Source [1] (guide.pdf, page 2):\nThe pump is blue." in text_of(user)
    assert "Source [2] is this image (net.png)" in text_of(user)
    assert text_of(user).endswith("Question: What is it?")
    assert [(s.label, s.page_number) for s in prompt.sources] == [(1, 2), (2, None)]


def test_original_image_is_passed_to_the_model_before_the_question(tmp_path):
    prompt = prompt_builder.build_rag_prompt("Q", [picture(tmp_path / "net.png")], [], None, 8000)
    parts = prompt.turns[-1].parts
    image_index = next(i for i, p in enumerate(parts) if isinstance(p, ImagePart))

    assert parts[image_index].path == tmp_path / "net.png"
    assert image_index < len(parts) - 1


def test_context_budget_drops_passages_that_do_not_fit():
    items = [passage("a " * 300), passage("b " * 300)]
    prompt = prompt_builder.build_rag_prompt("Q", items, [], None, max_context_chars=600)

    assert len(prompt.sources) == 1


def test_history_is_limited_and_mode_filtered():
    history = [
        message("user", "general q", "general", 1),
        message("assistant", "general a", "general", 1),
        message("user", "kb q", i=2),
        message("assistant", "kb a [1].", i=2),
    ]
    selected = prompt_builder.select_history(history, "knowledge", limit=6)
    assert [m.content for m in selected] == ["kb q", "kb a [1]."]
    # A window must not start with an assistant turn.
    assert prompt_builder.select_history(history, "general", limit=3)[0].role == "user"
    assert prompt_builder.select_history(history, "general", limit=0) == []

    turns = prompt_builder.history_turns(selected, include_images=False)
    assert text_of(turns[1]) == "kb a ."  # stale citation number removed


def test_latest_attachment_is_replayed_for_follow_ups(tmp_path):
    path = tmp_path / "shot.png"
    path.write_bytes(b"x")
    first = message("user", "what is this?").model_copy(update={"attachment_path": str(path)})

    turns = prompt_builder.history_turns([first, message("assistant", "a")], include_images=True)

    assert [type(p) for p in turns[0].parts] == [TextPart, ImagePart, TextPart]
    assert "[A]" in turns[0].parts[0].text


def test_citation_parsing():
    assert prompt_builder.cited_labels("x [1], y [2, 3] and [Source 4].") == {1, 2, 3, 4}
    assert prompt_builder.cited_labels("no citations [a]") == set()


@pytest.mark.parametrize("answer", [
    "NOT_FOUND",
    "NOT_FOUND [1].",
    prompt_builder.INSUFFICIENT_ANSWER,
    "The provided sources do not contain information about the retail price of one robot.",
    "The chief executive of Verdant Robotics is not mentioned in the provided sources [1, 2, 3].",
])
def test_refusals_are_detected_however_they_are_worded(answer):
    assert prompt_builder.is_insufficient(answer)


@pytest.mark.parametrize("answer", [
    "The battery runs for 6.5 hours [1].",
    "The sources do not mention the price, but the budget is 180,000 euros [1].",
    "A full charge takes 90 minutes [1]. The sources do not state the battery weight.",
    "The robot does not contain a camera cover [1].",
])
def test_partial_and_normal_answers_are_not_refusals(answer):
    assert not prompt_builder.is_insufficient(answer)
