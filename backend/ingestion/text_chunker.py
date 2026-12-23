"""Character-based chunking that prefers natural boundaries.

A chunk never spans two pages, so every chunk has one unambiguous page number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.ingestion.document_loader import Page

# Tried in this order when a piece of text is still longer than the chunk size.
_SEPARATORS = (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+")


@dataclass(frozen=True)
class Chunk:
    index: int
    page_number: int | None
    text: str


def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for text in split_text(page.text, chunk_size, chunk_overlap):
            chunks.append(Chunk(index=len(chunks), page_number=page.number, text=text))
    return chunks


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split ``text`` into pieces of at most ``chunk_size`` characters."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    if not text:
        return []

    chunks: list[str] = []
    current = ""
    for unit in _split_units(text, chunk_size, 0):
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        # Start the next chunk with the end of this one, if it still fits.
        tail = _tail(current, chunk_overlap)
        current = f"{tail} {unit}".strip() if len(tail) + 1 + len(unit) <= chunk_size else unit
    if current:
        chunks.append(current)
    return chunks


def _split_units(text: str, limit: int, level: int) -> list[str]:
    """Break text into units no longer than ``limit``."""
    if len(text) <= limit:
        return [text]
    if level >= len(_SEPARATORS):
        return [text[i : i + limit] for i in range(0, len(text), limit)]
    units: list[str] = []
    for part in re.split(_SEPARATORS[level], text):
        if part.strip():
            units.extend(_split_units(part.strip(), limit, level + 1))
    return units


def _tail(text: str, length: int) -> str:
    """The last ``length`` characters of ``text``, starting at a word boundary."""
    if length <= 0:
        return ""
    if len(text) <= length:
        return text
    tail = text[-length:]
    if not text[-length - 1].isspace():
        _, _, tail = tail.partition(" ")
    return tail.strip()
