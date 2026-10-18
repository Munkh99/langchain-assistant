"""The user's model pick (config.configurable -> runtime context) drives every model call."""

import pytest
from deepagents import create_deep_agent
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from langchain_assistant import agent, models
from langchain_assistant.models import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    ModelContext,
    ModelSelectionMiddleware,
    resolve,
)


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("gemini-3.5-flash-lite", "high", ("gemini-3.5-flash-lite", "high")),
        ("gemini-3.7-flash", "medium", ("gemini-3.7-flash", "medium")),
        (None, None, (DEFAULT_MODEL, DEFAULT_EFFORT)),
        ("gpt-4o", "high", (DEFAULT_MODEL, "high")),  # unlisted model, valid effort
        ("gemini-3.7-flash", "max", ("gemini-3.7-flash", DEFAULT_EFFORT)),  # unsupported effort
        ("", "", (DEFAULT_MODEL, DEFAULT_EFFORT)),
        (["gemini-3.7-flash"], {"level": "high"}, (DEFAULT_MODEL, DEFAULT_EFFORT)),  # unhashable junk
        (42, 3, (DEFAULT_MODEL, DEFAULT_EFFORT)),
    ],
)
def test_resolve_falls_back_to_the_defaults(model, effort, expected):
    assert resolve(model, effort) == expected


def test_the_registry_is_consistent():
    ids = [m["id"] for m in models.MODELS]
    assert ids == ["gemini-3.7-flash", "gemini-3.5-flash-lite"]
    assert models.DEFAULT_MODEL in ids
    assert all(models.DEFAULT_EFFORT in m["efforts"] for m in models.MODELS)


def request_with(context, model_settings=None) -> ModelRequest:
    return ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=[],
        runtime=Runtime(context=context),
        model_settings=model_settings,
    )


class Clients:
    """Stands in for get_model_gemini: one fake client per model id, recording each lookup."""

    def __init__(self):
        self.lookups: list[str] = []
        self.by_id: dict[str, GenericFakeChatModel] = {}

    def __call__(self, model_id: str) -> GenericFakeChatModel:
        self.lookups.append(model_id)
        return self.by_id.setdefault(model_id, GenericFakeChatModel(messages=iter([])))


def test_the_call_runs_on_the_picked_client_and_thinking_level():
    clients = Clients()
    seen = []
    ModelSelectionMiddleware(get_model=clients).wrap_model_call(
        request_with({"model": "gemini-3.5-flash-lite", "effort": "high"}), seen.append
    )
    (request,) = seen
    assert request.model is clients.by_id["gemini-3.5-flash-lite"]
    assert request.model_settings == {"thinking_level": "high"}


async def test_the_async_call_runs_on_the_pick():
    clients = Clients()
    seen = []

    async def handler(request):
        seen.append(request)

    await ModelSelectionMiddleware(get_model=clients).awrap_model_call(
        request_with({"model": "gemini-3.5-flash-lite", "effort": "medium"}), handler
    )
    (request,) = seen
    assert request.model is clients.by_id["gemini-3.5-flash-lite"]
    assert request.model_settings == {"thinking_level": "medium"}


def test_thinking_levels_share_the_model_client():
    """The thinking level goes with each call, so each model needs exactly one client."""
    clients = Clients()
    seen = []
    middleware = ModelSelectionMiddleware(get_model=clients)
    for effort in ("low", "high"):
        middleware.wrap_model_call(request_with({"model": "gemini-3.7-flash", "effort": effort}), seen.append)
    assert seen[0].model is seen[1].model
    assert [request.model_settings["thinking_level"] for request in seen] == ["low", "high"]


def test_other_model_settings_are_kept():
    seen = []
    ModelSelectionMiddleware(get_model=Clients()).wrap_model_call(
        request_with({"effort": "high"}, model_settings={"temperature": 0}), seen.append
    )
    assert seen[0].model_settings == {"temperature": 0, "thinking_level": "high"}


@pytest.mark.parametrize("context", [None, {}, "not a dict"])
def test_no_pick_means_the_default_model(context):
    clients = Clients()
    seen = []
    ModelSelectionMiddleware(get_model=clients).wrap_model_call(request_with(context), seen.append)
    assert clients.lookups == [DEFAULT_MODEL]
    assert seen[0].model_settings == {"thinking_level": DEFAULT_EFFORT}


def test_without_a_factory_it_uses_get_model_gemini_at_call_time(monkeypatch):
    clients = Clients()
    monkeypatch.setattr(models, "get_model_gemini", clients)
    ModelSelectionMiddleware().wrap_model_call(request_with({"model": "gemini-3.7-flash"}), lambda request: None)
    assert clients.lookups == ["gemini-3.7-flash"]


# -- wired into the deep agent ---------------------------------------------------------------


class ToolCallingFake(GenericFakeChatModel):
    """GenericFakeChatModel can't bind tools, and agents bind theirs before every call."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_the_general_purpose_override_matches_the_default_plus_the_pick():
    selection = ModelSelectionMiddleware()
    spec = agent.general_purpose_subagent(selection)
    assert spec["name"] == GENERAL_PURPOSE_SUBAGENT["name"]
    assert spec["description"] == GENERAL_PURPOSE_SUBAGENT["description"]
    assert spec["system_prompt"] == GENERAL_PURPOSE_SUBAGENT["system_prompt"]
    assert spec["middleware"] == [selection]
    assert spec["skills"] == agent.SKILLS_SOURCES
    assert spec["interrupt_on"] == agent.INTERRUPT_ON
    assert "tools" not in spec  # inherits the main agent's tools, like the default
    assert "model" not in spec  # inherits the main agent's base model, like the default


async def test_make_graph_wires_the_pick(monkeypatch):
    built = {}
    monkeypatch.setattr(agent, "get_model_gemini", lambda *_: GenericFakeChatModel(messages=iter([])))
    monkeypatch.setattr(agent, "create_deep_agent", lambda **kwargs: built.update(kwargs))
    await agent.make_graph()
    assert built["context_schema"] is ModelContext
    assert any(isinstance(m, ModelSelectionMiddleware) for m in built["middleware"])
    general_purpose = [s for s in built["subagents"] if s.get("name") == "general-purpose"]
    assert len(general_purpose) == 1
    assert isinstance(general_purpose[0]["middleware"][0], ModelSelectionMiddleware)
    assert built["interrupt_on"] == agent.INTERRUPT_ON


async def test_the_task_subagent_runs_on_the_pick_too():
    replies = ToolCallingFake(
        messages=iter(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {"description": "Say hi.", "subagent_type": "general-purpose"},
                            "id": "call_1",
                        }
                    ],
                ),
                AIMessage("hi from the subagent"),
                AIMessage("done"),
            ]
        )
    )
    picks = []

    def get_model(model_id):
        picks.append(model_id)
        return replies

    graph = create_deep_agent(
        model=replies,
        tools=[agent.send_email],
        middleware=[ModelSelectionMiddleware(get_model=get_model)],
        subagents=[agent.general_purpose_subagent(ModelSelectionMiddleware(get_model=get_model))],
        context_schema=ModelContext,
    )
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Delegate a greeting."}]},
        context={"model": "gemini-3.5-flash-lite", "effort": "high"},
    )
    assert result["messages"][-1].content == "done"
    # main agent -> task subagent -> main agent, all on the pick
    assert picks == ["gemini-3.5-flash-lite"] * 3
