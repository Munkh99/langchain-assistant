"""The Gemini provider builds one client per model and reuses it."""

from types import SimpleNamespace

import pytest

from langchain_assistant.providers import gemini


class FakeChat:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture(autouse=True)
def fake_vertex(monkeypatch):
    monkeypatch.setattr(gemini, "ChatGoogleGenerativeAI", FakeChat)
    monkeypatch.setattr(gemini, "_credentials", lambda: SimpleNamespace(project_id="test-project"))
    gemini.get_model_gemini.cache_clear()
    yield
    gemini.get_model_gemini.cache_clear()


def test_one_client_per_model():
    flash = gemini.get_model_gemini("gemini-3.7-flash")
    assert gemini.get_model_gemini("gemini-3.7-flash") is flash
    lite = gemini.get_model_gemini("gemini-3.5-flash-lite")
    assert lite is not flash
    assert flash.kwargs["model"] == "gemini-3.7-flash"
    assert lite.kwargs["model"] == "gemini-3.5-flash-lite"


def test_default_thinking_level_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "medium")
    assert gemini.get_model_gemini("gemini-3.7-flash").kwargs["thinking_level"] == "medium"


def test_keeps_vertex_and_reasoning_settings():
    kwargs = gemini.get_model_gemini("gemini-3.7-flash").kwargs
    assert kwargs["vertexai"] is True
    assert kwargs["include_thoughts"] is True
    assert kwargs["output_version"] == "v1"
