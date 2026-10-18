"""GET /models lists what the UI may offer (mounted through langgraph.json `http.app`)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from langchain_assistant.models import DEFAULT_MODEL, MODELS
from langchain_assistant.webapp import app

ROOT = Path(__file__).parent.parent


def test_lists_the_models_and_the_default():
    response = TestClient(app).get("/models")
    assert response.status_code == 200
    assert response.json() == {"default": DEFAULT_MODEL, "models": MODELS}


@pytest.mark.parametrize("config", ["langgraph.json", "langgraph.auth.json"])
def test_both_configs_mount_the_routes(config):
    http = json.loads((ROOT / config).read_text())["http"]
    assert http["app"] == "./src/langchain_assistant/webapp.py:app"
