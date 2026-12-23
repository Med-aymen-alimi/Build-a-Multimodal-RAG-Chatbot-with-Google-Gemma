"""Chat view: welcome screen, messages, sources and input."""

from __future__ import annotations

import streamlit as st
from api_client import ApiError
from components.common import (
    MODES,
    attachment_bytes,
    badge,
    escape_markdown,
    get_client,
    image_bytes,
    safe_answer,
)

IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
DOCUMENT_EXTENSIONS = ("pdf", "txt", "docx")

SUGGESTIONS = {
    "knowledge": [
        "How long does the Sprig-4 battery last?",
        "What does error code E-17 mean?",
        "Show me the neural network architecture and explain it.",
        "When are software releases deployed?",
    ],
    "general": [
        "What is retrieval-augmented generation?",
        "Explain the difference between an embedding model and a generative model.",
    ],
}

GROUNDING = {
    "grounded": ("Grounded in your knowledge base", "green"),
    "retrieved_uncited": ("Sources retrieved, but none cited — please verify", "yellow"),
    "insufficient": ("Not enough information in the knowledge base", "red"),
    "direct_image": ("From your attached image [A], not the knowledge base", "blue"),
    "general": ("General knowledge — not grounded", "grey"),
}


def render_chat() -> None:
    mode = st.session_state.mode
    badge(f"{MODES[mode]} mode", "blue" if mode == "knowledge" else "grey")
    if notice := st.session_state.pop("notice", None):
        st.success(notice)

    messages = _load_messages()
    if not messages and "pending" not in st.session_state:
        _welcome(mode)
    for message in messages:
        _render_message(message)

    submitted = st.chat_input(
        "Ask a question, or attach an image or document",
        accept_file=True,
        file_type=[*IMAGE_EXTENSIONS, *DOCUMENT_EXTENSIONS],
    )
    if submitted:
        upload = submitted.files[0] if submitted.files else None
        _send(submitted.text, (upload.name, upload.getvalue()) if upload else None)
    elif "pending" in st.session_state:
        _send(st.session_state.pop("pending"), None)


def _load_messages() -> list[dict]:
    conversation_id = st.session_state.conversation_id
    if not conversation_id:
        return []
    try:
        return get_client().conversation(conversation_id)["messages"]
    except ApiError as error:
        if error.status == 404:
            st.session_state.conversation_id = None
        else:
            st.error(error.message)
        return []


def _welcome(mode: str) -> None:
    subtitle = (
        "Ask about your documents and images. EmbeddingGemma 2 finds the relevant text and "
        "pictures; Gemma 4 reads them and answers with sources."
        if mode == "knowledge"
        else "Chat with Gemma 4 directly. Your knowledge base is not searched in this mode."
    )
    st.html(f'<div class="hero"><h1>What would you like to know?</h1><p>{subtitle}</p></div>')
    columns = st.columns(2)
    for index, question in enumerate(SUGGESTIONS[mode]):
        if columns[index % 2].button(question, key=f"suggest-{index}", width="stretch"):
            st.session_state.pending = question
            st.rerun()


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["content"])
            if message.get("attachment_name"):
                try:
                    st.image(attachment_bytes(message["id"]), width=260)
                except ApiError:
                    st.caption(f"Attachment unavailable: {message['attachment_name']}")
            return

        label, colour = GROUNDING.get(message["grounding"], ("", "grey"))
        badge(label, colour)
        st.markdown(safe_answer(message["content"]))
        if message["sources"]:
            _render_sources(message)
        if message.get("latency_ms") is not None:
            st.caption(f"Answered in {message['latency_ms'] / 1000:.1f} s")


def _render_sources(message: dict) -> None:
    sources = message["sources"]
    images = [s for s in sources if s["modality"] == "image"]
    if images:
        for column, source in zip(st.columns(max(len(images), 2)), images):
            with column:
                try:
                    st.image(image_bytes(source["source_id"]), width="stretch")
                    st.caption(f"[{source['label']}] {escape_markdown(source['filename'])}")
                except ApiError:
                    st.caption(f"[{source['label']}] image no longer in the knowledge base")

    cited = sum(s["cited"] for s in sources)
    with st.expander(f"Sources ({len(sources)} retrieved, {cited} cited)"):
        for source in sources:
            page = f" · page {source['page_number']}" if source.get("page_number") else ""
            chunk = (
                f" · chunk {source['chunk_index'] + 1}"
                if source.get("chunk_index") is not None
                else ""
            )
            mark = "✅ cited" if source["cited"] else "not cited"
            st.markdown(
                f"**\\[{source['label']}\\] {escape_markdown(source['filename'])}**{page}{chunk} "
                f"· similarity {source['score']:.2f} · {mark}"
            )
            if source.get("excerpt"):
                st.text(source["excerpt"])


def _send(text: str, upload: tuple[str, bytes] | None) -> None:
    client = get_client()
    question = (text or "").strip()
    image = None

    if upload:
        extension = upload[0].rsplit(".", 1)[-1].lower()
        if extension in IMAGE_EXTENSIONS:
            image = upload  # answered directly; not added to the knowledge base
            question = question or "Describe this image."
        else:
            try:
                with st.spinner(f"Indexing {upload[0]}…"):
                    client.upload_document(*upload)
                st.session_state.notice = (
                    f"Added {escape_markdown(upload[0])} to the knowledge base."
                )
            except ApiError as error:
                if error.status != 409:  # already indexed is fine here
                    st.error(error.message)
                    return
            if not question:
                st.rerun()
    if not question:
        return

    with st.chat_message("user"):
        st.text(question)
        if image:
            st.image(image[1], width=260)
    try:
        with st.spinner("Thinking… Gemma 4 runs locally, so this can take a few minutes on a CPU."):
            response = client.chat(
                question,
                st.session_state.mode,
                st.session_state.conversation_id,
                st.session_state.get("top_k_text", 4),
                st.session_state.get("top_k_images", 2),
                image,
            )
    except ApiError as error:
        st.error(f"No answer was generated. {error.message}")
        return
    st.session_state.conversation_id = response["conversation_id"]
    st.rerun()
