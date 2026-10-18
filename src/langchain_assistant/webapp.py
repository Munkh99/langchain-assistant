"""Extra HTTP routes served next to the agent (langgraph.json `http.app`)."""

from fastapi import FastAPI

from langchain_assistant.models import DEFAULT_MODEL, MODELS

app = FastAPI()


@app.get("/models")
def list_models() -> dict:
    """The models the UI may offer. A run that names any other model gets the default."""
    return {"default": DEFAULT_MODEL, "models": MODELS}
