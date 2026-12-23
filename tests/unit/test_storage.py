"""SQLite metadata and ChromaDB vector storage."""

from backend.database.metadata_store import MetadataStore, utc_now
from backend.database.schemas import ChunkRecord, DocumentRecord, MessageRecord
from backend.database.vector_store import VectorStore
from tests.conftest import bag_of_words


def document(document_id: str = "d1") -> DocumentRecord:
    return DocumentRecord(
        id=document_id, kind="file", title="t", filename="t.txt", file_type="txt",
        file_path="t.txt", file_hash=document_id, size_bytes=1, chunk_size=100,
        chunk_overlap=10, status="pending", created_at=utc_now(),
    )


def test_deleting_a_document_cascades_to_chunks(tmp_path):
    store = MetadataStore(tmp_path / "db.sqlite3")
    store.insert_document(document())
    chunk = ChunkRecord(id="c1", document_id="d1", chunk_index=0, text="x", created_at=utc_now())
    store.replace_chunks("d1", [chunk], page_count=None, chunk_size=100, chunk_overlap=10)
    assert store.get_document("d1").chunk_count == 1
    assert store.get_document("d1").status == "indexed"

    store.delete_document("d1")

    assert store.get_chunk("c1") is None


def test_messages_keep_order_and_cascade(tmp_path):
    store = MetadataStore(tmp_path / "db.sqlite3")
    conversation = store.create_conversation("hello")
    messages = [
        MessageRecord(
            id=str(i), conversation_id=conversation.id, role=role, content=str(i),
            mode="general", created_at=utc_now(),
        )
        for i, role in enumerate(["user", "assistant", "user", "assistant"])
    ]
    store.add_messages(messages[:2])
    store.add_messages(messages[2:])
    assert [m.content for m in store.list_messages(conversation.id)] == ["0", "1", "2", "3"]

    store.delete_conversation(conversation.id)

    assert store.get_message("0") is None


def test_vector_query_ranks_by_cosine_similarity(tmp_path):
    store = VectorStore(tmp_path / "chroma", 768)
    texts = {"a": "solar panel maintenance", "b": "chocolate cake recipe"}
    for key, text in texts.items():
        store.upsert("text", [key], [bag_of_words(text)], [{"source_id": key}])

    hits = store.query("text", bag_of_words("solar panel"), limit=10)

    assert [h.id for h in hits] == ["a", "b"]
    assert 0 < hits[0].score <= 1.0001
    assert hits[0].score > hits[1].score


def test_vector_delete_and_modality_isolation(tmp_path):
    store = VectorStore(tmp_path / "chroma", 768)
    store.upsert("text", ["a"], [bag_of_words("one")], [{"source_id": "s"}])
    store.upsert("image", ["s"], [bag_of_words("two")], [{"source_id": "s"}])

    store.delete_source("text", "s")

    assert (store.count("text"), store.count("image")) == (0, 1)
    assert store.query("text", bag_of_words("one"), 5) == []
