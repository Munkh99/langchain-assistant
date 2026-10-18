"""Gemini on Vertex AI; authenticates with a Google service account from the environment."""

import json
import os
from functools import cache

from google.oauth2 import service_account
from langchain_google_genai import ChatGoogleGenerativeAI

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


@cache
def _credentials():
    """Service account from GOOGLE_SERVICE_ACCOUNT_JSON (JSON content, for deployment)
    or GOOGLE_SERVICE_ACCOUNT_JSON_PATH (file path, for local dev)."""
    if info := os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON"):
        return service_account.Credentials.from_service_account_info(
            json.loads(info), scopes=_SCOPES
        )
    if path := os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON_PATH"):
        return service_account.Credentials.from_service_account_file(path, scopes=_SCOPES)
    raise RuntimeError(
        "No Google credentials: set GOOGLE_SERVICE_ACCOUNT_JSON (JSON content) "
        "or GOOGLE_SERVICE_ACCOUNT_JSON_PATH (file path)."
    )


@cache
def get_model_gemini(model: str) -> ChatGoogleGenerativeAI:
    """One client per Gemini model, created once so all runs share its HTTP connection pool.

    The user's thinking level is sent with each call (see ModelSelectionMiddleware), so it
    doesn't need a client of its own.
    """
    credentials = _credentials()
    return ChatGoogleGenerativeAI(
        model=model,
        vertexai=True,
        project=os.getenv("GOOGLE_CLOUD_PROJECT", credentials.project_id),
        location=os.getenv("GEMINI_LOCATION", "global"),
        credentials=credentials,
        # Default thinking depth (low, medium or high) for calls that don't set their own.
        thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "low"),
        # Return thought summaries as {"type": "reasoning"} blocks so the UI can show them.
        include_thoughts=True,
        output_version="v1",
        max_output_tokens=int(os.getenv("GEMINI_MAX_TOKENS", "16384")),
    )
