"""Runs the real Streamlit script against the real API (test-double models)."""

import sys
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
sys.path.insert(0, str(FRONTEND))  # as `streamlit run` does

import api_client  # noqa: E402


@pytest.fixture
def ui(client, monkeypatch):
    def use_test_client(self, base_url="http://testserver"):
        self.base_url, self._client = base_url, client

    monkeypatch.setattr(api_client.ApiClient, "__init__", use_test_client)
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=60)
    yield app
    st.cache_resource.clear()


def page_text(app: AppTest) -> str:
    return " ".join(str(element.value) for element in app.markdown)


def test_welcome_screen_and_sidebar(ui):
    ui.run()

    assert not ui.exception
    assert [b.label for b in ui.button if b.key and b.key.startswith("suggest-")]
    assert {m.label: m.value for m in ui.metric} == {"Documents": "0", "Images": "0", "Chunks": "0"}


def test_asking_a_question_shows_answer_and_sources(ui, client):
    client.post(
        "/api/documents/upload",
        files={"file": ("pump.txt", b"The irrigation pump pressure is three bar.")},
    )
    ui.run()

    ui.chat_input[0].set_value("What is the irrigation pump pressure?").run()

    assert not ui.exception
    assert "The answer is in the first source [1]." in page_text(ui)
    assert r"pump\.txt" in page_text(ui)  # Markdown-escaped source name
    assert [e.label for e in ui.expander if e.label.startswith("Sources")] == [
        "Sources (1 retrieved, 1 cited)"
    ]
    assert len(client.get("/api/conversations").json()) == 1


def test_history_can_be_opened_from_any_view(ui, client):
    reply = client.post("/api/chat", data={"message": "Hello", "mode": "general"}).json()
    conversation_id = reply["conversation_id"]
    ui.run()
    ui.radio(key="view").set_value("Knowledge base").run()

    ui.button(key=f"open-{conversation_id}").click().run()

    assert not ui.exception
    assert ui.session_state["view"] == "Chat"
    assert ui.session_state["conversation_id"] == conversation_id
    assert "The answer is in the first source [1]." in page_text(ui)

    next(b for b in ui.button if "New conversation" in b.label).click().run()
    assert ui.session_state["conversation_id"] is None


def test_model_failure_is_shown_to_the_user(ui, generator):
    generator.fail = True
    ui.run()
    ui.radio(key="mode").set_value("general").run()

    ui.chat_input[0].set_value("Hello").run()

    assert not ui.exception
    assert any("No answer was generated" in error.value for error in ui.error)


def test_knowledge_view_adds_text(ui, client):
    ui.run()
    ui.radio(key="view").set_value("Knowledge base").run()

    ui.text_input[0].input("Budget")
    ui.text_area[0].input("The budget is 180000 euros.")
    next(b for b in ui.button if b.label == "Add text").click().run()

    assert not ui.exception
    assert [c["title"] for c in client.get("/api/context").json()] == ["Budget"]
    assert any("Added" in s.value for s in ui.success)


def test_backend_down_is_explained(monkeypatch):
    def unreachable(self, base_url="http://127.0.0.1:1"):
        import httpx

        self.base_url, self._client = base_url, httpx.Client(base_url=base_url)

    monkeypatch.setattr(api_client.ApiClient, "__init__", unreachable)
    st.cache_resource.clear()
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=60).run()

    assert not app.exception
    assert any("Cannot reach the backend" in error.value for error in app.error)
    st.cache_resource.clear()
