"""Sidebar: navigation, mode, history, status and settings."""

from __future__ import annotations

import streamlit as st
from api_client import ApiError
from components.common import LOGO_HTML, MODES, escape_markdown, get_client

VIEWS = ("Chat", "Knowledge base")


def render_sidebar() -> None:
    client = get_client()
    with st.sidebar:
        st.html(
            f'<div class="brand">{LOGO_HTML}<div><div class="brand-name">Lumen</div>'
            '<div class="brand-tag">Multimodal knowledge assistant</div></div></div>'
        )
        st.button(
            "＋ New conversation",
            width="stretch",
            type="primary",
            on_click=_open_conversation,
            args=(None,),
        )

        st.radio("View", VIEWS, key="view", horizontal=True, label_visibility="collapsed")
        st.radio(
            "Answering mode",
            list(MODES),
            key="mode",
            format_func=MODES.get,
            help="Knowledge Base answers only from your indexed content, with sources. "
            "General Chat uses Gemma 4 without retrieval.",
        )

        try:
            conversations = client.conversations()
            stats = client.stats()
            health = client.health()
        except ApiError as error:
            st.error(error.message)
            return

        _history(conversations)
        _knowledge_status(stats)
        _models(health)
        _settings(health)


def _open_conversation(conversation_id: str | None) -> None:
    """A callback: it runs before the widgets exist, so it may change ``view``."""
    st.session_state.conversation_id = conversation_id
    st.session_state.view = VIEWS[0]


def _history(conversations: list[dict]) -> None:
    client = get_client()
    st.subheader("History", divider="gray")
    if not conversations:
        st.caption("No conversations yet.")
        return
    with st.container(height=min(60 + 52 * len(conversations), 260), border=False):
        for conversation in conversations:
            open_column, delete_column = st.columns([5, 1])
            active = conversation["id"] == st.session_state.conversation_id
            open_column.button(
                escape_markdown(conversation["title"]),
                key=f"open-{conversation['id']}",
                width="stretch",
                type="primary" if active else "secondary",
                on_click=_open_conversation,
                args=(conversation["id"],),
            )
            if delete_column.button(
                "", icon=":material/delete:", key=f"del-{conversation['id']}", help="Delete"
            ):
                client.delete_conversation(conversation["id"])
                if active:
                    st.session_state.conversation_id = None
                st.rerun()


def _knowledge_status(stats: dict) -> None:
    st.subheader("Knowledge base", divider="gray")
    documents, images, chunks = st.columns(3)
    documents.metric("Documents", stats["documents"] + stats["context_entries"])
    images.metric("Images", stats["images"])
    chunks.metric("Chunks", stats["chunks"])
    if stats["failed"]:
        st.warning(f"{stats['failed']} item(s) failed to index. See Knowledge base.")


def _models(health: dict) -> None:
    generation, embedding = health["generation"], health["embedding"]
    with st.expander("Models"):
        st.markdown(f"**Generation**  \n`{generation['model_id']}`")
        runtime = {"llama_cpp": "llama.cpp (official QAT q4_0)", "transformers": "Transformers"}
        st.caption(f"Runtime: {runtime.get(generation['backend'], generation['backend'])}")
        st.markdown(f"**Embedding**  \n`{embedding['model_id']}`")
        st.caption("Loaded" if embedding["loaded"] else "Loads on first use")
        for status in (generation, embedding):
            if status.get("error"):
                st.error(status["error"])


def _settings(health: dict) -> None:
    defaults = health["settings"]
    st.session_state.setdefault("top_k_text", defaults["top_k_text"])
    st.session_state.setdefault("top_k_images", defaults["top_k_images"])
    with st.expander("Retrieval settings"):
        st.slider("Text passages (top K)", 0, 10, key="top_k_text")
        st.slider("Images (top K)", 0, 4, key="top_k_images")
        st.caption(
            f"Similarity thresholds: text ≥ {defaults['text_score_threshold']}, "
            f"image ≥ {defaults['image_score_threshold']}. Set in `.env`."
        )
