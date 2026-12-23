"""End-to-end behaviour through the HTTP API, with test-double models."""

from pathlib import Path

from backend.models.generation_model import ImagePart
from backend.rag.prompt_builder import INSUFFICIENT_ANSWER
from tests.conftest import png_bytes

PUMP = b"The irrigation pump pressure is three bar. Flush the nozzle weekly."
RED = (255, 0, 0)


def upload(client, name: str, data: bytes, kind: str = "documents", **form):
    return client.post(f"/api/{kind}/upload", files={"file": (name, data)}, data=form)


def ask(client, message: str, **form):
    files = form.pop("files", None)
    return client.post("/api/chat", data={"message": message, **form}, files=files)


# --- Ingestion ---------------------------------------------------------------


def test_document_upload_list_and_delete_removes_everything(client, container):
    response = upload(client, "pump.txt", PUMP)
    assert response.status_code == 201
    record = response.json()
    assert (record["status"], record["chunk_count"]) == ("indexed", 1)
    assert container.vectors.count("text") == 1
    assert Path(record["file_path"]).read_bytes() == PUMP

    assert [d["id"] for d in client.get("/api/documents").json()] == [record["id"]]
    assert client.delete(f"/api/documents/{record['id']}").status_code == 204

    assert client.get("/api/documents").json() == []
    assert container.vectors.count("text") == 0
    assert container.metadata.count("chunks") == 0
    assert not Path(record["file_path"]).exists()


def test_duplicate_is_rejected_unless_replaced(client, container):
    first = upload(client, "pump.txt", PUMP).json()

    duplicate = upload(client, "copy.txt", PUMP)
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["details"]["existing_id"] == first["id"]

    replaced = upload(client, "copy.txt", PUMP, replace="true")
    assert replaced.status_code == 201
    assert [d["filename"] for d in client.get("/api/documents").json()] == ["copy.txt"]
    assert container.vectors.count("text") == 1


def test_failed_replace_keeps_the_previous_index(client, container, embedder):
    upload(client, "pump.txt", PUMP)
    upload(client, "red.png", png_bytes(RED), "images")
    embedder.fail = True

    assert upload(client, "pump.txt", PUMP, replace="true").status_code == 503
    assert upload(client, "red.png", png_bytes(RED), "images", replace="true").status_code == 503

    assert (container.vectors.count("text"), container.vectors.count("image")) == (1, 1)
    assert client.get("/api/documents").json()[0]["status"] == "indexed"
    assert client.get("/api/images").json()[0]["status"] == "indexed"


def test_embedding_failure_is_reported_and_can_be_retried(client, container, embedder):
    embedder.fail = True
    response = upload(client, "pump.txt", PUMP)

    assert response.status_code == 503
    [record] = client.get("/api/documents").json()
    assert record["status"] == "failed"
    assert "unavailable" in record["error_message"]
    assert container.vectors.count("text") == 0

    embedder.fail = False
    assert upload(client, "pump.txt", PUMP).status_code == 201


def test_failed_reindex_keeps_the_previous_index(client, container, embedder):
    record = upload(client, "pump.txt", PUMP).json()
    embedder.fail = True

    result = client.post("/api/knowledge-base/reindex").json()

    assert record["id"] in result["failures"]
    assert container.vectors.count("text") == 1
    assert client.get("/api/documents").json()[0]["status"] == "indexed"


def test_reindex_replaces_vectors(client, container):
    upload(client, "pump.txt", PUMP)
    upload(client, "red.png", png_bytes(RED), "images")

    result = client.post("/api/knowledge-base/reindex").json()

    assert (result["documents_reindexed"], result["images_reindexed"]) == (1, 1)
    assert (container.vectors.count("text"), container.vectors.count("image")) == (1, 1)


def test_upload_validation(client):
    assert upload(client, "tool.exe", b"MZ").status_code == 415
    assert upload(client, "fake.pdf", b"not a pdf").status_code == 415
    assert upload(client, "empty.txt", b"").status_code == 400
    assert upload(client, "big.txt", b"a" * (1024 * 1024 + 1)).status_code == 413
    assert upload(client, "fake.png", b"nope", "images").status_code == 415
    assert client.delete("/api/documents/missing").status_code == 404
    assert client.post("/api/context", json={"title": "", "text": "x"}).status_code == 422


def test_path_components_in_filenames_are_discarded(client, container):
    record = upload(client, "../../evil.txt", PUMP).json()

    assert record["filename"] == "evil.txt"
    assert Path(record["file_path"]).parent == container.settings.documents_dir


def test_image_ingestion_and_download(client, container):
    data = png_bytes(RED, (48, 24))
    record = upload(client, "red.png", data, "images").json()

    assert (record["width"], record["height"], record["status"]) == (48, 24, "indexed")
    assert client.get(f"/api/images/{record['id']}/file").content == data
    assert client.delete(f"/api/images/{record['id']}").status_code == 204
    assert container.vectors.count("image") == 0


def test_context_entries(client):
    body = {"title": "Budget", "text": "The budget is 180000 euros."}
    record = client.post("/api/context", json=body).json()

    assert record["kind"] == "context"
    assert client.get("/api/context").json()[0]["text"] == body["text"]
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{record['id']}").status_code == 404
    assert client.delete(f"/api/context/{record['id']}").status_code == 204


# --- Chat ----------------------------------------------------------------------


def test_grounded_answer_has_sources(client, generator):
    upload(client, "pump.txt", PUMP)

    body = ask(client, "What is the irrigation pump pressure?").json()
    reply = body["assistant_message"]

    assert body["used_model"] is True
    assert reply["grounding"] == "grounded"
    [source] = reply["sources"]
    assert (source["filename"], source["cited"]) == ("pump.txt", True)
    assert "three bar" in source["excerpt"]


def test_answer_without_citations_is_not_called_grounded(client, generator):
    upload(client, "pump.txt", PUMP)
    generator.answer = "Three bar."

    reply = ask(client, "irrigation pump pressure").json()["assistant_message"]

    assert reply["grounding"] == "retrieved_uncited"


def test_model_reporting_insufficient_context(client, generator):
    upload(client, "pump.txt", PUMP)
    generator.answer = "NOT_FOUND [1]"

    reply = ask(client, "irrigation pump colour").json()["assistant_message"]

    assert reply["grounding"] == "insufficient"
    assert reply["content"] == INSUFFICIENT_ANSWER  # the marker is never shown
    assert not any(source["cited"] for source in reply["sources"])


def test_no_relevant_source_means_no_model_call(client, generator):
    upload(client, "pump.txt", PUMP)

    body = ask(client, "zebra migration astronomy").json()

    assert body["used_model"] is False
    assert body["assistant_message"]["grounding"] == "insufficient"
    assert body["assistant_message"]["sources"] == []
    assert generator.calls == []


def test_retrieved_image_reaches_the_generator(client, generator):
    record = upload(client, "red.png", png_bytes(RED), "images").json()

    reply = ask(client, "red").json()["assistant_message"]

    assert reply["sources"][0]["modality"] == "image"
    images = [p for p in generator.calls[0][-1].parts if isinstance(p, ImagePart)]
    assert [str(p.path) for p in images] == [record["file_path"]]


def test_general_mode_skips_retrieval(client, generator):
    upload(client, "pump.txt", PUMP)

    reply = ask(client, "irrigation pump pressure", mode="general").json()["assistant_message"]

    assert (reply["grounding"], reply["sources"]) == ("general", [])
    assert "three bar" not in str(generator.calls[0])


def test_attached_image_is_answered_directly_and_not_indexed(client, container, generator):
    files = {"image": ("shot.png", png_bytes(RED))}
    body = ask(client, "what is this?", files=files).json()

    assert body["assistant_message"]["grounding"] == "direct_image"
    assert container.vectors.count("image") == 0
    message_id = body["user_message"]["id"]
    assert client.get(f"/api/messages/{message_id}/attachment").status_code == 200

    # The follow-up still sees the picture.
    ask(client, "and now?", conversation_id=body["conversation_id"])
    assert any(isinstance(p, ImagePart) for t in generator.calls[-1] for p in t.parts)


def test_attached_image_is_not_attributed_to_the_knowledge_base(client, generator):
    upload(client, "pump.txt", PUMP)
    generator.answer = "I see a red square."
    files = {"image": ("shot.png", png_bytes(RED))}
    question = "describe the irrigation pump pressure picture"

    body = ask(client, question, files=files).json()

    # Even though the text would match the document, a new attachment is not searched.
    assert body["assistant_message"]["grounding"] == "direct_image"
    assert body["assistant_message"]["sources"] == []
    assert "three bar" not in str(generator.calls[-1])

    # A follow-up does search, and keeps the image apart from numbered sources.
    generator.answer = "It is red [A]."
    follow_up = ask(
        client, "irrigation pump pressure colour", conversation_id=body["conversation_id"]
    ).json()["assistant_message"]

    assert follow_up["grounding"] == "direct_image"
    assert [s["cited"] for s in follow_up["sources"]] == [False]
    assert "cite [A]" in str(generator.calls[-1][0])


def test_conversation_lifecycle(client, generator):
    first = ask(client, "Hello there", mode="general").json()
    conversation_id = first["conversation_id"]
    ask(client, "And again", mode="general", conversation_id=conversation_id)

    assert [t.role for t in generator.calls[-1]] == ["system", "user", "assistant", "user"]
    [summary] = client.get("/api/conversations").json()
    assert (summary["title"], summary["message_count"]) == ("Hello there", 4)
    assert len(client.get(f"/api/conversations/{conversation_id}").json()["messages"]) == 4

    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 204
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404


def test_generation_failure_stores_nothing(client, container, generator):
    generator.fail = True
    files = {"image": ("shot.png", png_bytes(RED))}

    response = ask(client, "what is this?", files=files)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert client.get("/api/conversations").json() == []
    assert list(container.settings.attachments_dir.iterdir()) == []


def test_chat_validation(client):
    assert ask(client, "   ").status_code == 400
    assert ask(client, "hi", mode="other").status_code == 422
    assert ask(client, "hi", conversation_id="missing").status_code == 404


def test_health_stats_and_openapi(client):
    upload(client, "pump.txt", PUMP)

    assert client.get("/api/health").json()["status"] == "ok"
    stats = client.get("/api/knowledge-base/stats").json()
    assert (stats["documents"], stats["chunks"], stats["text_vectors"]) == (1, 1, 1)
    assert "/api/chat" in client.get("/openapi.json").json()["paths"]
