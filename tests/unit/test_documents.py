"""Document extraction and text chunking."""

import io

import docx
import pytest
from fpdf import FPDF

from backend.core.exceptions import IngestionError, UnsupportedFileTypeError
from backend.ingestion.document_loader import Page, check_signature, load_document
from backend.ingestion.text_chunker import chunk_pages, split_text


def make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    for text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_pdf_keeps_page_numbers_and_skips_blank_pages():
    pages = load_document(make_pdf(["First page", "", "Third page"]), "pdf")
    assert [(p.number, p.text.strip()) for p in pages] == [(1, "First page"), (3, "Third page")]


def test_pdf_without_text_is_an_error():
    with pytest.raises(IngestionError, match="OCR"):
        load_document(make_pdf([""]), "pdf")


def test_corrupt_pdf_is_an_ingestion_error():
    with pytest.raises(IngestionError):
        load_document(b"%PDF-1.7 not really", "pdf")


def test_txt_accepts_utf8_bom_and_windows_1252():
    assert load_document("héllo".encode("utf-8-sig"), "txt")[0].text == "héllo"
    assert load_document("héllo".encode("cp1252"), "txt")[0].text == "héllo"


def test_docx_reads_paragraphs_and_tables_in_order():
    document = docx.Document()
    document.add_paragraph("before")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "key", "value"
    document.add_paragraph("after")
    buffer = io.BytesIO()
    document.save(buffer)

    text = load_document(buffer.getvalue(), "docx")[0].text
    assert text.index("before") < text.index("key | value") < text.index("after")


@pytest.mark.parametrize(
    ("data", "file_type"),
    [(b"plain text", "pdf"), (b"plain text", "docx"), (b"ab\x00cd", "txt")],
)
def test_content_must_match_extension(data, file_type):
    with pytest.raises(UnsupportedFileTypeError):
        check_signature(data, file_type)


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = split_text(text, chunk_size=100, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.split()[0] in previous.split()  # shared context
    # No word is lost and none is cut in half.
    assert {w for c in chunks for w in c.split()} == set(text.split())


def test_overlong_word_is_hard_split():
    assert [len(c) for c in split_text("x" * 250, 100, 0)] == [100, 100, 50]


def test_short_and_empty_text():
    assert split_text("short", 100, 10) == ["short"]
    assert split_text("   ", 100, 10) == []
    with pytest.raises(ValueError):
        split_text("text", 10, 10)


def test_chunks_never_span_pages():
    chunks = chunk_pages([Page(1, "alpha " * 40), Page(2, "beta " * 40)], 100, 20)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.page_number for c in chunks} == {1, 2}
    assert all("beta" not in c.text for c in chunks if c.page_number == 1)
