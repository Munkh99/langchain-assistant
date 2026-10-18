"""The chat models users may pick, and the middleware that runs each model call on their pick.

The UI lists MODELS (GET /models, webapp.py) and sends the pick as config.configurable
{"model", "effort"}; langgraph-api copies configurable into the runtime context. Anything not
listed falls back to the defaults, so a client can't reach any other model.
"""

from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.language_models import BaseChatModel

from langchain_assistant.providers import get_model_gemini

EFFORTS = ["low", "medium", "high"]

MODELS: list[dict[str, Any]] = [
    {"id": "gemini-3.7-flash", "name": "Gemini 3.7 Flash", "efforts": EFFORTS},
    {"id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "efforts": EFFORTS},
]
DEFAULT_MODEL = "gemini-3.7-flash"
# Gemini's thinking level; the same default as GEMINI_THINKING_LEVEL.
DEFAULT_EFFORT = "low"

_BY_ID = {m["id"]: m for m in MODELS}


class ModelContext(TypedDict, total=False):
    """The user's pick, from the run's config.configurable."""

    model: str
    effort: str


def resolve(model: object, effort: object) -> tuple[str, str]:
    """The listed model and supported effort to use; anything else falls back to the defaults."""
    model_id = model if isinstance(model, str) and model in _BY_ID else DEFAULT_MODEL
    efforts = _BY_ID[model_id]["efforts"]
    return model_id, effort if isinstance(effort, str) and effort in efforts else DEFAULT_EFFORT


class ModelSelectionMiddleware(AgentMiddleware):
    """Runs each model call on the user's pick (Deep Agents docs: "Select a model at runtime").

    The pick's model selects one of the Gemini clients (one per model); its thinking level is
    sent with the call.
    """

    def __init__(self, get_model: Callable[[str], BaseChatModel] | None = None) -> None:
        super().__init__()
        self._get_model = get_model

    def _with_pick(self, request: ModelRequest) -> ModelRequest:
        context = request.runtime.context if request.runtime is not None else None
        pick = context if isinstance(context, dict) else {}
        model_id, effort = resolve(pick.get("model"), pick.get("effort"))
        get_model = self._get_model or get_model_gemini
        return request.override(
            model=get_model(model_id),
            model_settings={**request.model_settings, "thinking_level": effort},
        )

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._with_pick(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        return await handler(self._with_pick(request))
