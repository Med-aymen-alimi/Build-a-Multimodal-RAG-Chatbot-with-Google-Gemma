"""Text extraction for PDF, TXT and DOCX files."""

from __future__ import annotations

import io
from dataclasses import dataclass

from backend.core.exceptions import IngestionError, UnsupportedFileTypeError

DOCUMENT_TYPES = ("pdf", "txt", "docx")


@dataclass(frozen=True)
class Page:
    """A block of text. ``number`` is None for formats without fixed pages."""

    number: int | None
    text: str


def check_signature(data: bytes, file_type: str) -> None:
    """Reject files whose content does not match their extension."""
    if file_type == "pdf" and b"%PDF-" not in data[:1024]:
        raise UnsupportedFileTypeError("The file has a .pdf extension but is not a PDF.")
    if file_type == "docx" and not data.startswith(b"PK"):
        raise UnsupportedFileTypeError("The file has a .docx extension but is not a DOCX file.")
    if file_type == "txt" and b"\x00" in data[:4096]:
        raise UnsupportedFileTypeError("The file looks binary, not plain text.")


def load_document(data: bytes, file_type: str) -> list[Page]:
    """Extract the text of a document, keeping PDF page numbers."""
    loaders = {"pdf": _load_pdf, "txt": _load_txt, "docx": _load_docx}
    if file_type not in loaders:
        raise UnsupportedFileTypeError(f"Unsupported document type: .{file_type}")
    pages = [page for page in loaders[file_type](data) if page.text.strip()]
    if not pages:
        hint = (
            " A scanned PDF has no text layer and this project does not run OCR; "
            "upload the pages as images instead."
            if file_type == "pdf"
            else ""
        )
        raise IngestionError(f"No extractable text was found in the document.{hint}")
    return pages


def _load_pdf(data: bytes) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestionError("The PDF is password protected.")
        return [
            Page(number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
    except PyPdfError as error:
        raise IngestionError(f"The PDF could not be read: {error}") from error


def _load_txt(data: bytes) -> list[Page]:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return [Page(number=None, text=data.decode(encoding))]
        except UnicodeDecodeError:
            continue
    raise IngestionError("The text file is neither UTF-8 nor Windows-1252 encoded.")


def _load_docx(data: bytes) -> list[Page]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as error:  # python-docx raises several unrelated types
        raise IngestionError(f"The DOCX file could not be read: {error}") from error

    blocks: list[str] = []
    # iter_inner_content keeps paragraphs and tables in reading order.
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            blocks.append(block.text)
        elif isinstance(block, Table):
            for row in block.rows:
                blocks.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [Page(number=None, text="\n\n".join(b for b in blocks if b.strip()))]
