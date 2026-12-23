"""Small shared UI helpers."""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import streamlit as st
from api_client import ApiClient

STYLES = Path(__file__).resolve().parents[1] / "styles" / "theme.css"

# An original mark: four linked nodes, one per accent colour.
_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="38" height="38" viewBox="0 0 38 38">
<path d="M9 19 L19 8 L30 19 L19 30 Z" fill="none" stroke="#dadce0" stroke-width="2.5"/>
<circle cx="19" cy="8" r="6" fill="#1a73e8"/><circle cx="30" cy="19" r="6" fill="#d93025"/>
<circle cx="19" cy="30" r="6" fill="#f9ab00"/><circle cx="9" cy="19" r="6" fill="#188038"/>
</svg>"""
# st.html removes inline SVG, so the mark is embedded as an image.
LOGO_HTML = (
    '<img alt="" width="38" height="38" src="data:image/svg+xml;base64,'
    f'{base64.b64encode(_LOGO_SVG.encode()).decode()}">'
)

MODES = {"knowledge": "Knowledge Base", "general": "General Chat"}


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


def load_styles() -> None:
    st.html(f"<style>{STYLES.read_text(encoding='utf-8')}</style>")


def badge(text: str, colour: str) -> None:
    st.html(f'<span class="badge badge-{colour}">{html.escape(text)}</span>')


def escape_markdown(text: str) -> str:
    """For names typed or uploaded by users, shown inside Markdown."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~])", r"\\\1", text)


def safe_answer(text: str) -> str:
    """Drop Markdown images from model output.

    A malicious document could make the model emit a remote image URL, which
    the browser would fetch, leaking conversation content.
    """
    return re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)


@st.cache_data(show_spinner=False, max_entries=100)
def image_bytes(image_id: str) -> bytes:
    return get_client().image_file(image_id)


@st.cache_data(show_spinner=False, max_entries=50)
def attachment_bytes(message_id: str) -> bytes:
    return get_client().attachment(message_id)
