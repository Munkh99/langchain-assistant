"""Gemini on Vertex AI; authenticates with a Google service account from the environment."""

import json
import os

from google.oauth2 import service_account
from langchain_google_genai import ChatGoogleGenerativeAI

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

_model = None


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


def get_model_gemini():
    """Create the Gemini chat model once so all runs share one HTTP connection pool."""
    global _model
    if _model is None:
        credentials = _credentials()
        _model = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            vertexai=True,
            project=os.getenv("GOOGLE_CLOUD_PROJECT", credentials.project_id),
            location=os.getenv("GEMINI_LOCATION", "global"),
            credentials=credentials,
            # Thinking depth: low, medium or high (some models also accept minimal).
            thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "low"),
            # Return thought summaries as {"type": "reasoning"} blocks so the UI can show them.
            include_thoughts=True,
            output_version="v1",
            max_output_tokens=int(os.getenv("GEMINI_MAX_TOKENS", "16384")),
        )
    return _model
