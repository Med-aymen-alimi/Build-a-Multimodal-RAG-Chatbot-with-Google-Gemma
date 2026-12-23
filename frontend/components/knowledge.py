"""Knowledge base view: upload files, add text, browse, re-index and delete."""

from __future__ import annotations

import streamlit as st
from api_client import ApiError
from components.common import escape_markdown, get_client, image_bytes

IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
DOCUMENT_EXTENSIONS = ("pdf", "txt", "docx")
STATUS = {"indexed": "✅ indexed", "pending": "⏳ pending", "failed": "❌ failed"}


def render_knowledge() -> None:
    st.header("Knowledge base")
    _show_flash()
    upload_tab, text_tab, library_tab = st.tabs(["Upload files", "Add text", "Library"])
    with upload_tab:
        _upload()
    with text_tab:
        _add_text()
    with library_tab:
        _library()


def _show_flash() -> None:
    """Messages queued before a rerun."""
    for level, text in st.session_state.pop("flash", []):
        getattr(st, level)(text)


def _flash(level: str, text: str) -> None:
    st.session_state.setdefault("flash", []).append((level, text))


def _upload() -> None:
    client = get_client()
    with st.form("upload", clear_on_submit=True, border=False):
        files = st.file_uploader(
            "PDF, TXT, DOCX, PNG, JPG or WEBP",
            type=[*DOCUMENT_EXTENSIONS, *IMAGE_EXTENSIONS],
            accept_multiple_files=True,
        )
        replace = st.checkbox("Re-index files that are already in the knowledge base")
        submitted = st.form_submit_button("Add to knowledge base", type="primary")
    if not submitted:
        return
    if not files:
        st.info("Choose at least one file.")
        return

    progress = st.progress(0.0)
    for number, file in enumerate(files, start=1):
        name = escape_markdown(file.name)
        progress.progress((number - 1) / len(files), text=f"Indexing {name}…")
        is_image = file.name.rsplit(".", 1)[-1].lower() in IMAGE_EXTENSIONS
        upload = client.upload_image if is_image else client.upload_document
        try:
            record = upload(file.name, file.getvalue(), replace)
        except ApiError as error:
            level = "warning" if error.status == 409 else "error"
            _flash(level, f"**{name}**: {escape_markdown(error.message)}")
        else:
            detail = (
                f"{record['width']}×{record['height']} px"
                if is_image
                else f"{record['chunk_count']} chunk(s)"
            )
            _flash("success", f"**{name}** indexed: {detail}")
    st.rerun()


def _add_text() -> None:
    with st.form("context", clear_on_submit=True, border=False):
        title = st.text_input("Title", max_chars=200)
        text = st.text_area("Text to add to the knowledge base", height=220)
        submitted = st.form_submit_button("Add text", type="primary")
    if not submitted:
        return
    if not title.strip() or not text.strip():
        st.info("Enter both a title and some text.")
        return
    try:
        with st.spinner("Embedding…"):
            record = get_client().add_context(title, text)
    except ApiError as error:
        st.error(error.message)
        return
    _flash("success", f"Added: {record['chunk_count']} chunk(s) indexed.")
    st.rerun()


def _library() -> None:
    client = get_client()
    try:
        documents, contexts, images = client.documents(), client.contexts(), client.images()
    except ApiError as error:
        st.error(error.message)
        return
    if not (documents or contexts or images):
        st.info("Nothing indexed yet. Add files or text first.")
        return

    if st.button("Re-index everything", help="Re-reads the stored originals and re-embeds them"):
        _reindex()

    if documents:
        st.subheader("Documents", divider="gray")
        for record in documents:
            pages = f" · {record['page_count']} page(s)" if record["page_count"] else ""
            _row(record, "documents", f"{record['chunk_count']} chunk(s){pages}")
    if contexts:
        st.subheader("Custom text", divider="gray")
        for record in contexts:
            _row(record, "context", f"{record['chunk_count']} chunk(s)")
            with st.expander("Show text"):
                st.text(record["text"])
    if images:
        st.subheader("Images", divider="gray")
        for start in range(0, len(images), 3):
            for column, record in zip(st.columns(3), images[start : start + 3]):
                with column, st.container(border=True):
                    try:
                        st.image(image_bytes(record["id"]), width="stretch")
                    except ApiError:
                        st.caption("Preview unavailable")
                    _row(record, "images", f"{record['width']}×{record['height']} px", compact=True)


def _row(record: dict, kind: str, detail: str, compact: bool = False) -> None:
    title = record["title"] if kind == "context" else record["filename"]
    info = f"**{escape_markdown(title)}**  \n{STATUS[record['status']]} · {detail}"
    if compact:
        st.markdown(info)
        reindex_column, delete_column = st.columns(2)
    else:
        info_column, reindex_column, delete_column = st.columns([6, 2, 2])
        info_column.markdown(info)
    if record["error_message"]:
        st.error(record["error_message"])

    if reindex_column.button("Re-index", key=f"reindex-{record['id']}", width="stretch"):
        _reindex(
            document_ids=[] if kind == "images" else [record["id"]],
            image_ids=[record["id"]] if kind == "images" else [],
        )
    if delete_column.button("Delete", key=f"delete-{record['id']}", width="stretch"):
        try:
            get_client().delete(kind, record["id"])
        except ApiError as error:
            _flash("error", error.message)
        else:
            _flash("success", f"Deleted {escape_markdown(title)}.")
        st.rerun()


def _reindex(document_ids: list[str] | None = None, image_ids: list[str] | None = None) -> None:
    try:
        with st.spinner("Re-indexing…"):
            result = get_client().reindex(document_ids, image_ids)
    except ApiError as error:
        _flash("error", error.message)
    else:
        total = result["documents_reindexed"] + result["images_reindexed"]
        _flash("success", f"Re-indexed {total} item(s).")
        for reason in result["failures"].values():
            _flash("error", reason)
    st.rerun()
