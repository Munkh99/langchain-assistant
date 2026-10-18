# Model Picker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Users pick the model (`gemini-3.7-flash` or `gemini-3.5-flash-lite`) and its thinking level in the chat composer. Every model call in the run uses that pick, including calls in the `task` subagent.

**Architecture:**
- The backend owns the list (`models.py`) and serves it at `GET /models` through `http.app`.
- A `wrap_model_call` middleware reads `{model, effort}` from the runtime context. langgraph-api copies `config.configurable` into the context.
- The middleware swaps in a cached Gemini model. Unlisted values fall back to the default.
- The UI shows assistant-ui's props-driven model selector. A small child component copies the pick into `composer.runConfig.custom`, which `useStreamRuntime` sends as `config.configurable`.

**Tech Stack:**
- Backend: Python 3.12, deepagents 0.7.23, langchain 1.x middleware, langgraph-api 0.16 (`langgraph dev`), FastAPI, pytest with pytest-asyncio.
- UI: Next.js 16, `@assistant-ui/react` 0.15.25, `@assistant-ui/react-langchain` 0.0.33, shadcn registry `@assistant-ui/elements-model-selector`, vitest 5 (node environment).

**Spec:** `docs/superpowers/specs/2026-10-18-model-picker-design.md`

## Global Constraints

**Repos and runtime:**
- Backend repo: `/Users/munkhdelger/PythonProjects/langchain_assistant`. UI repo: `/Users/munkhdelger/PythonProjects/data-agent-assistant-ui`.
- Run Python with `.venv/bin/python`, because `uv` isn't on the non-login shell PATH. Tests: `.venv/bin/python -m pytest`.
- Develop and verify against `langgraph dev`. Don't start Docker. Don't run the agent-server integration suite.
- No LangSmith.

**Models and contract:**
- Models: exactly `gemini-3.7-flash` (default) and `gemini-3.5-flash-lite`, both with efforts `["low", "medium", "high"]`. Default effort is `"low"`.
- Run contract: `config.configurable = {"model": "<id>", "effort": "low" | "medium" | "high"}`. A missing or unlisted value falls back to the default, never fails a run, and never reaches the provider.
- `GET /models` returns `{"default": "gemini-3.7-flash", "models": [{"id", "name", "efforts"}]}`.
- Use prebuilt LangChain and assistant-ui pieces. Write custom code only for the gaps the spec names.

**Git:**
- **No commits.** The user reviews the whole diff first. Leave the changes uncommitted, and stage nothing.
- Before Task 1, the user decides what happens to the async-subagent work already staged in the backend (`agent.py`, `researcher.py`, `notifications.py`, `tests/test_async_subagents.py`). This plan edits `agent.py` and `tests/test_async_subagents.py` on top of the current working copy.
- UI work happens on a new branch `feat/model-picker`, created from the UI repo's current branch `chore/remove-auth`, which has login disabled for development.

## Review Focus

1. **Junk in `configurable`:** a list, a number, an empty string or an unknown id for `model` or `effort` must fall back to the defaults, not raise. Pinned by the parametrized `resolve` test in Task 2.
2. **A stale or corrupted pick in localStorage:** a model the backend no longer lists, broken JSON, or storage that throws (private mode) must start from the backend default. Pinned by the storage and `initialPick` tests in Task 5.
3. **`/models` failing or returning HTML** (for example a proxy 502): the picker stays hidden and chat still works on the backend default. Pinned by the `parseModelList` and `fetchModelList` tests in Task 5.
4. **A new thread resets the composer and clears its run config:** the pick must be re-applied before the next send. Pinned by the "empty run config" test of `withPick` in Task 5, plus the manual check in Task 7.
5. **Other `runConfig.custom` keys** must survive a model switch, and switching to a model without efforts must drop a stale `effort`. Pinned by the `withPick` tests in Task 5.

---

### Task 1: Gemini provider builds one model per (model, thinking level)

**Files:**
- Modify: `src/langchain_assistant/providers/gemini.py` (whole file)
- Test: `tests/test_gemini_provider.py` (new)

**Interfaces:**
- Consumes: nothing new.
- Produces: `get_model_gemini(model: str | None = None, thinking_level: str | None = None) -> ChatGoogleGenerativeAI`. It is cached per argument pair and has `.cache_clear()`. With no arguments it reads `GEMINI_MODEL` and `GEMINI_THINKING_LEVEL` as today, so `researcher.py` keeps working unchanged.

- [ ] **Step 1: Write the failing test**

Create `tests/test_gemini_provider.py`:

```python
"""The Gemini provider builds one chat model per (model, thinking level) and reuses it."""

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


def test_one_model_per_model_and_thinking_level():
    flash_high = gemini.get_model_gemini("gemini-3.7-flash", "high")
    assert gemini.get_model_gemini("gemini-3.7-flash", "high") is flash_high
    assert gemini.get_model_gemini("gemini-3.7-flash", "low") is not flash_high
    assert gemini.get_model_gemini("gemini-3.5-flash-lite", "high") is not flash_high
    assert flash_high.kwargs["model"] == "gemini-3.7-flash"
    assert flash_high.kwargs["thinking_level"] == "high"


def test_without_arguments_it_reads_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-env-model")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "medium")
    model = gemini.get_model_gemini()
    assert model.kwargs["model"] == "gemini-env-model"
    assert model.kwargs["thinking_level"] == "medium"


def test_keeps_vertex_and_reasoning_settings():
    kwargs = gemini.get_model_gemini("gemini-3.7-flash", "low").kwargs
    assert kwargs["vertexai"] is True
    assert kwargs["include_thoughts"] is True
    assert kwargs["output_version"] == "v1"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_gemini_provider.py -v`
Expected: errors in the fixture with `AttributeError: 'function' object has no attribute 'cache_clear'`.

- [ ] **Step 3: Write the implementation**

Replace `src/langchain_assistant/providers/gemini.py` with:

```python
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
def get_model_gemini(
    model: str | None = None, thinking_level: str | None = None
) -> ChatGoogleGenerativeAI:
    """One Gemini chat model per (model, thinking level), created once so runs share its HTTP
    connection pool. Without arguments: GEMINI_MODEL and GEMINI_THINKING_LEVEL."""
    credentials = _credentials()
    return ChatGoogleGenerativeAI(
        model=model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
        vertexai=True,
        project=os.getenv("GOOGLE_CLOUD_PROJECT", credentials.project_id),
        location=os.getenv("GEMINI_LOCATION", "global"),
        credentials=credentials,
        # Thinking depth: low, medium or high (some models also accept minimal).
        thinking_level=thinking_level or os.getenv("GEMINI_THINKING_LEVEL", "low"),
        # Return thought summaries as {"type": "reasoning"} blocks so the UI can show them.
        include_thoughts=True,
        output_version="v1",
        max_output_tokens=int(os.getenv("GEMINI_MAX_TOKENS", "16384")),
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_gemini_provider.py tests/test_async_subagents.py -v`
Expected: all PASS. `test_async_subagents.py` still patches `get_model_gemini` and still passes until Task 3 changes `agent.py`.

- [ ] **Step 5: Leave uncommitted.** Don't stage or commit; the user reviews at the end.

---

### Task 2: Model registry and `ModelSelectionMiddleware`

**Files:**
- Create: `src/langchain_assistant/models.py`
- Test: `tests/test_model_selection.py` (new)

**Interfaces:**
- Consumes: `get_model_gemini(model, thinking_level)` from Task 1.
- Produces, all in `langchain_assistant.models`:
  - `MODELS: list[dict]`, each `{"id": str, "name": str, "efforts": list[str]}`
  - `DEFAULT_MODEL = "gemini-3.7-flash"`, `DEFAULT_EFFORT = "low"`
  - `class ModelContext(TypedDict, total=False)` with `model: str` and `effort: str`
  - `resolve(model: object, effort: object) -> tuple[str, str]`
  - `get_chat_model(model_id: str, effort: str) -> BaseChatModel`
  - `class ModelSelectionMiddleware(AgentMiddleware)` with `__init__(self, get_model: Callable[[str, str], BaseChatModel] | None = None)`. `None` means it looks up `get_chat_model` when each call is made, so tests can monkeypatch it.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_model_selection.py`:

```python
"""The user's model pick (config.configurable -> runtime context) drives every model call."""

import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.runtime import Runtime

from langchain_assistant import models
from langchain_assistant.models import DEFAULT_EFFORT, DEFAULT_MODEL, ModelSelectionMiddleware, resolve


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


def request_with(context) -> ModelRequest:
    return ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=[],
        runtime=Runtime(context=context),
    )


class PickRecorder:
    """Stands in for get_chat_model: records each pick, returns one marker model per pick."""

    def __init__(self):
        self.picks: list[tuple[str, str]] = []
        self.models: dict[tuple[str, str], GenericFakeChatModel] = {}

    def __call__(self, model_id: str, effort: str) -> GenericFakeChatModel:
        self.picks.append((model_id, effort))
        return self.models.setdefault((model_id, effort), GenericFakeChatModel(messages=iter([])))


def test_the_call_runs_on_the_picked_model():
    recorder = PickRecorder()
    seen = []
    ModelSelectionMiddleware(get_model=recorder).wrap_model_call(
        request_with({"model": "gemini-3.5-flash-lite", "effort": "high"}),
        lambda request: seen.append(request.model),
    )
    assert recorder.picks == [("gemini-3.5-flash-lite", "high")]
    assert seen == [recorder.models[("gemini-3.5-flash-lite", "high")]]


async def test_the_async_call_runs_on_the_picked_model():
    recorder = PickRecorder()
    seen = []

    async def handler(request):
        seen.append(request.model)

    await ModelSelectionMiddleware(get_model=recorder).awrap_model_call(
        request_with({"model": "gemini-3.5-flash-lite", "effort": "medium"}), handler
    )
    assert recorder.picks == [("gemini-3.5-flash-lite", "medium")]
    assert seen == [recorder.models[("gemini-3.5-flash-lite", "medium")]]


@pytest.mark.parametrize("context", [None, {}, "not a dict"])
def test_no_pick_means_the_default_model(context):
    recorder = PickRecorder()
    ModelSelectionMiddleware(get_model=recorder).wrap_model_call(request_with(context), lambda request: None)
    assert recorder.picks == [(DEFAULT_MODEL, DEFAULT_EFFORT)]


def test_without_a_factory_it_uses_get_chat_model_at_call_time(monkeypatch):
    recorder = PickRecorder()
    monkeypatch.setattr(models, "get_chat_model", recorder)
    ModelSelectionMiddleware().wrap_model_call(request_with({"model": "gemini-3.7-flash"}), lambda request: None)
    assert recorder.picks == [("gemini-3.7-flash", DEFAULT_EFFORT)]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_model_selection.py -v`
Expected: collection error, `ModuleNotFoundError: No module named 'langchain_assistant.models'`.

- [ ] **Step 3: Write the implementation**

Create `src/langchain_assistant/models.py`:

```python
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


def get_chat_model(model_id: str, effort: str) -> BaseChatModel:
    """The chat model for a resolved pick. Every listed model is Gemini on Vertex for now."""
    return get_model_gemini(model_id, effort)


class ModelSelectionMiddleware(AgentMiddleware):
    """Runs each model call on the user's pick (Deep Agents docs: "Select a model at runtime")."""

    def __init__(self, get_model: Callable[[str, str], BaseChatModel] | None = None) -> None:
        super().__init__()
        self._get_model = get_model

    def _with_pick(self, request: ModelRequest) -> ModelRequest:
        context = request.runtime.context if request.runtime is not None else None
        pick = context if isinstance(context, dict) else {}
        get_model = self._get_model or get_chat_model
        return request.override(model=get_model(*resolve(pick.get("model"), pick.get("effort"))))

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._with_pick(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        return await handler(self._with_pick(request))
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_model_selection.py tests/test_gemini_provider.py -v`
Expected: all PASS.

- [ ] **Step 5: Leave uncommitted.**

---

### Task 3: Wire the pick into the agent and the `task` subagent

**Files:**
- Modify: `src/langchain_assistant/agent.py` (imports, a new `INTERRUPT_ON` constant, `_middleware()`, a new `general_purpose_subagent()`, `make_graph()`)
- Modify: `tests/test_async_subagents.py:22` (fixture patches the new model factory)
- Test: `tests/test_model_selection.py` (append)

**Interfaces:**
- Consumes from Task 2: `DEFAULT_MODEL`, `DEFAULT_EFFORT`, `ModelContext`, `ModelSelectionMiddleware`, `get_chat_model`.
- Produces, in `langchain_assistant.agent`:
  - `INTERRUPT_ON: dict`
  - `general_purpose_subagent(model_selection: ModelSelectionMiddleware) -> SubAgent`
  - `make_graph()` builds with `context_schema=ModelContext`, `ModelSelectionMiddleware` in the main middleware, and the general-purpose override first in `subagents`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_model_selection.py`, extend the imports at the top of the file so they read:

```python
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
```

Then append to the end of the file:

```python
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
    monkeypatch.setattr(agent, "get_chat_model", lambda *_: GenericFakeChatModel(messages=iter([])))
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

    def get_model(model_id, effort):
        picks.append((model_id, effort))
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
    assert picks == [("gemini-3.5-flash-lite", "high")] * 3
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_model_selection.py -v`
Expected: the three new tests FAIL with `AttributeError: module 'langchain_assistant.agent' has no attribute 'general_purpose_subagent'` (and `... 'get_chat_model'` for `test_make_graph_wires_the_pick`).

- [ ] **Step 3: Change `agent.py`**

3a. Replace the provider import `from langchain_assistant.providers import get_model_gemini` with these two imports:

```python
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT, SubAgent
```

(put this line right after `from deepagents.backends import CompositeBackend, StateBackend, StoreBackend`)

```python
from langchain_assistant.models import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    ModelContext,
    ModelSelectionMiddleware,
    get_chat_model,
)
```

(put this block right before `from langchain_assistant.namespaces import ...`)

3b. Directly under `SYSTEM_PROMPT = """..."""`, add:

```python
# Human-in-the-loop: the run pauses on these tool calls until the user decides.
INTERRUPT_ON = {
    "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
}
```

3c. In `_middleware()`, change the first line to:

```python
    middleware = [SeedSkillsMiddleware(), ReloadSkillsMiddleware(), ModelSelectionMiddleware()]
```

3d. Directly above `async def make_graph():`, add:

```python
def general_purpose_subagent(model_selection: ModelSelectionMiddleware) -> SubAgent:
    """deepagents' default `task` subagent with the user's model pick applied.

    deepagents doesn't pass custom middleware to the general-purpose subagent it adds itself, so
    delegated work would always run on the default model. This replaces it with the same name,
    description and prompt; tools, base model and permissions are inherited as before.
    """
    return {
        **GENERAL_PURPOSE_SUBAGENT,
        "middleware": [model_selection],
        "skills": SKILLS_SOURCES,
        "interrupt_on": INTERRUPT_ON,
    }
```

3e. Replace the body of `make_graph()` with:

```python
    """Graph factory used by `langgraph dev` (see langgraph.json)."""
    return create_deep_agent(
        # The default pick; ModelSelectionMiddleware swaps in the user's pick on every call.
        model=get_chat_model(DEFAULT_MODEL, DEFAULT_EFFORT),
        tools=[send_email],
        system_prompt=SYSTEM_PROMPT,
        backend=_backend(),
        middleware=_middleware(),
        subagents=[general_purpose_subagent(ModelSelectionMiddleware()), *_async_subagents()],
        # {"model", "effort"} from config.configurable (see models.py).
        context_schema=ModelContext,
        skills=SKILLS_SOURCES,
        # Organization skills come from this repo; the agent may read them, not edit them.
        permissions=[FilesystemPermission(operations=["write"], paths=[f"{SKILLS_ROUTE}**"], mode="deny")],
        interrupt_on=INTERRUPT_ON,
        name="langchain_assistant",
    )
```

- [ ] **Step 4: Point the old fixture at the new factory**

In `tests/test_async_subagents.py`, replace line 22:

```python
    monkeypatch.setattr(agent, "get_model_gemini", lambda: GenericFakeChatModel(messages=iter([AIMessage("hi")])))
```

with:

```python
    monkeypatch.setattr(agent, "get_chat_model", lambda *_: GenericFakeChatModel(messages=iter([AIMessage("hi")])))
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_model_selection.py tests/test_gemini_provider.py tests/test_async_subagents.py tests/test_reload_skills.py tests/test_skills_seed.py -v`
Expected: all PASS.

If `test_the_task_subagent_runs_on_the_pick_too` shows the subagent pick as `("gemini-3.7-flash", "low")`, the runtime context didn't reach the subagent. That is the spec's first risk. Stop and report it, without working around it. LangGraph merges the parent runtime into nested graphs (`parent_runtime.merge(runtime)` in `langgraph/pregel/main.py`), so this isn't expected.

- [ ] **Step 6: Leave uncommitted.**

---

### Task 4: `GET /models` route

**Files:**
- Create: `src/langchain_assistant/webapp.py`
- Modify: `langgraph.json` and `langgraph.auth.json` (add an `http` section)
- Test: `tests/test_models_route.py` (new)

**Interfaces:**
- Consumes from Task 2: `MODELS`, `DEFAULT_MODEL`.
- Produces: `GET /models` → `{"default": "gemini-3.7-flash", "models": [{"id", "name", "efforts"}, ...]}`, served by `langgraph dev` on port 2024 next to the agent API. The UI reaches it as `/api/langgraph/models`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_models_route.py`:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_models_route.py -v`
Expected: collection error, `ModuleNotFoundError: No module named 'langchain_assistant.webapp'`.

- [ ] **Step 3: Write the implementation**

Create `src/langchain_assistant/webapp.py`:

```python
"""Extra HTTP routes served next to the agent (langgraph.json `http.app`)."""

from fastapi import FastAPI

from langchain_assistant.models import DEFAULT_MODEL, MODELS

app = FastAPI()


@app.get("/models")
def list_models() -> dict:
    """The models the UI may offer. A run that names any other model gets the default."""
    return {"default": DEFAULT_MODEL, "models": MODELS}
```

In `langgraph.json`, add this key after `"python_version": "3.12"` (add a comma after that line):

```json
  "http": {
    "app": "./src/langchain_assistant/webapp.py:app"
  }
```

In `langgraph.auth.json`, add the same `http` key as a sibling of `"auth"` (add a comma after the `auth` object). The route is deliberately unauthenticated (no `enable_custom_route_auth`): the list isn't secret, and per-user model access is roadmap item 11.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_models_route.py tests/test_config.py -v`
Expected: all PASS. `test_config.py` covers the agent server's parsing of `langgraph.json`, which stores the `http` section.

- [ ] **Step 5: Leave uncommitted.**

---

### Task 5: Live check on `langgraph dev` (real Vertex calls)

**Files:** none in the repo. The check script lives in a scratch directory outside the repo.

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: evidence that the contract works end to end, which Tasks 6–7 rely on.

- [ ] **Step 1: Run the full unit suite for the agent**

Run: `.venv/bin/python -m pytest tests/test_model_selection.py tests/test_gemini_provider.py tests/test_models_route.py tests/test_async_subagents.py tests/test_reload_skills.py tests/test_skills_seed.py tests/test_config.py -q`
Expected: all pass, 0 failed.

- [ ] **Step 2: Start the backend**

Run it in the background: `.venv/bin/langgraph dev --no-browser --port 2024`
Wait until `curl -s http://127.0.0.1:2024/ok` returns `{"ok":true}`.

- [ ] **Step 3: Check the route**

Run: `curl -s http://127.0.0.1:2024/models`
Expected: `{"default":"gemini-3.7-flash","models":[{"id":"gemini-3.7-flash","name":"Gemini 3.7 Flash","efforts":["low","medium","high"]},{"id":"gemini-3.5-flash-lite","name":"Gemini 3.5 Flash-Lite","efforts":["low","medium","high"]}]}`

- [ ] **Step 4: Check that runs use the pick**

Save as `check_model_picker.py` in a scratch directory (not in the repo), then run it with `.venv/bin/python <path>/check_model_picker.py` from the backend repo:

```python
"""Live check of the model picker against `langgraph dev` (real Vertex calls)."""

import asyncio

from langgraph_sdk import get_client

GRAPH = "langchain_assistant"


async def model_names(client, prompt, configurable, subgraphs=False):
    """(namespace, model_name) for every model reply in one run; namespace "" is the main agent."""
    thread = await client.threads.create()
    seen = []
    async for part in client.runs.stream(
        thread["thread_id"],
        GRAPH,
        input={"messages": [{"role": "user", "content": prompt}]},
        config={"configurable": configurable},
        stream_mode="updates",
        stream_subgraphs=subgraphs,
    ):
        if not isinstance(part.data, dict):
            continue
        namespace = part.event.partition("|")[2]
        for update in part.data.values():
            messages = update.get("messages", []) if isinstance(update, dict) else []
            for message in messages if isinstance(messages, list) else []:
                name = isinstance(message, dict) and (message.get("response_metadata") or {}).get("model_name")
                if name:
                    seen.append((namespace, name))
    return seen


async def main():
    client = get_client(url="http://127.0.0.1:2024")
    for model in ("gemini-3.5-flash-lite", "gemini-3.7-flash"):
        seen = await model_names(client, "Reply with one word: ok", {"model": model, "effort": "low"})
        print(model, "->", seen)
        assert seen and all(name == model for _, name in seen), seen

    seen = await model_names(client, "Reply with one word: ok", {"model": "nope", "effort": "max"})
    print("unlisted ->", seen)
    assert seen and all(name == "gemini-3.7-flash" for _, name in seen), seen

    seen = await model_names(
        client,
        "Use the task tool with subagent_type general-purpose to answer 'what is 2+2?', then repeat its answer.",
        {"model": "gemini-3.5-flash-lite", "effort": "low"},
        subgraphs=True,
    )
    print("delegated ->", seen)
    assert any(namespace for namespace, _ in seen), "the model didn't delegate; run the script again"
    assert all(name == "gemini-3.5-flash-lite" for _, name in seen), seen
    print("OK")


asyncio.run(main())
```

Expected: four result lines, then `OK`. Every `model_name` matches the pick, `unlisted` shows `gemini-3.7-flash`, and `delegated` includes at least one entry with a non-empty namespace (the subagent).

- [ ] **Step 5: Stop `langgraph dev`** (stop the background process), unless Task 7 follows straight away.

---

### Task 6: UI — model list, pick and run-config helpers (pure functions)

**Files (UI repo):**
- Create: `lib/models.ts`
- Test: `lib/models.test.ts`

**Interfaces:**
- Consumes: the `GET /models` contract from Task 4.
- Produces, in `@/lib/models`:
  - `type PickableModel = { id: string; name: string; efforts?: readonly { id: string; name: string }[] }`. It is structurally assignable to assistant-ui's `ModelOption`.
  - `type ModelList = { defaultId: string; models: readonly PickableModel[] }`
  - `type ModelPick = { model: string; effort?: string }`
  - `type RunConfig = { readonly custom?: Record<string, unknown> }`
  - `PICK_STORAGE_KEY = "model-pick"`
  - `parseModelList(body: unknown): ModelList | null`
  - `fetchModelList(apiUrl: string, fetchImpl?: typeof fetch): Promise<ModelList | null>`
  - `initialPick(list: ModelList, stored: ModelPick | null): ModelPick`
  - `readStoredPick(storage: Pick<Storage, "getItem"> | undefined): ModelPick | null`
  - `storePick(storage: Pick<Storage, "setItem"> | undefined, pick: ModelPick): void`
  - `withPick(runConfig: RunConfig, pick: ModelPick): RunConfig | null`. It returns `null` when the run config already carries the pick.

- [ ] **Step 1: Create the branch**

Run: `git -C /Users/munkhdelger/PythonProjects/data-agent-assistant-ui checkout -b feat/model-picker`
Expected: `Switched to a new branch 'feat/model-picker'`.

- [ ] **Step 2: Write the failing tests**

Create `lib/models.test.ts`:

```ts
import { describe, expect, it, vi } from "vitest";

import {
  fetchModelList,
  initialPick,
  parseModelList,
  PICK_STORAGE_KEY,
  readStoredPick,
  storePick,
  withPick,
} from "@/lib/models";

const backendBody = {
  default: "gemini-3.7-flash",
  models: [
    { id: "gemini-3.7-flash", name: "Gemini 3.7 Flash", efforts: ["low", "medium", "high"] },
    { id: "gemini-3.5-flash-lite", name: "Gemini 3.5 Flash-Lite", efforts: ["low", "medium", "high"] },
  ],
};
const list = parseModelList(backendBody)!;

function memoryStorage(initial?: string) {
  const data = new Map<string, string>(initial === undefined ? [] : [[PICK_STORAGE_KEY, initial]]);
  return {
    data,
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => void data.set(key, value),
  };
}

describe("parseModelList", () => {
  it("maps the backend list to selector options with effort levels", () => {
    expect(list.defaultId).toBe("gemini-3.7-flash");
    expect(list.models[1]).toEqual({
      id: "gemini-3.5-flash-lite",
      name: "Gemini 3.5 Flash-Lite",
      efforts: [
        { id: "low", name: "Low" },
        { id: "medium", name: "Med" },
        { id: "high", name: "High" },
      ],
    });
  });

  it("returns null for anything that isn't a model list, so the picker stays hidden", () => {
    for (const body of [null, "<html>", 42, {}, { models: "x" }, { models: [] }, { models: [{ name: "no id" }] }]) {
      expect(parseModelList(body)).toBeNull();
    }
  });

  it("falls back to the first listed model when the default isn't listed", () => {
    const reordered = { default: "gone", models: [backendBody.models[1], backendBody.models[0]] };
    expect(parseModelList(reordered)!.defaultId).toBe("gemini-3.5-flash-lite");
  });

  it("leaves out effort levels for models without them", () => {
    expect(parseModelList({ models: [{ id: "m", name: "M" }] })!.models[0]).toEqual({ id: "m", name: "M" });
  });
});

describe("initialPick", () => {
  it("starts from the backend default and its first effort", () => {
    expect(initialPick(list, null)).toEqual({ model: "gemini-3.7-flash", effort: "low" });
  });

  it("restores a stored pick the backend still lists", () => {
    const stored = { model: "gemini-3.5-flash-lite", effort: "high" };
    expect(initialPick(list, stored)).toEqual(stored);
  });

  it("ignores a stored model the backend no longer lists", () => {
    expect(initialPick(list, { model: "gone", effort: "high" })).toEqual({ model: "gemini-3.7-flash", effort: "low" });
  });

  it("keeps a stored model but drops an effort it doesn't support", () => {
    expect(initialPick(list, { model: "gemini-3.5-flash-lite", effort: "max" })).toEqual({
      model: "gemini-3.5-flash-lite",
      effort: "low",
    });
  });
});

describe("stored pick", () => {
  it("round-trips through storage", () => {
    const storage = memoryStorage();
    storePick(storage, { model: "gemini-3.5-flash-lite", effort: "medium" });
    expect(readStoredPick(storage)).toEqual({ model: "gemini-3.5-flash-lite", effort: "medium" });
  });

  it("treats broken or foreign values as no pick", () => {
    for (const raw of ["{not json", "null", "42", '{"model":5}', ""]) {
      expect(readStoredPick(memoryStorage(raw))).toBeNull();
    }
  });

  it("survives storage that throws or is missing", () => {
    const throwing = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("quota");
      },
    };
    expect(readStoredPick(throwing)).toBeNull();
    expect(() => storePick(throwing, { model: "m" })).not.toThrow();
    expect(readStoredPick(undefined)).toBeNull();
  });
});

describe("withPick", () => {
  it("adds the pick to an empty run config, as after a composer reset", () => {
    expect(withPick({}, { model: "gemini-3.7-flash", effort: "low" })).toEqual({
      custom: { model: "gemini-3.7-flash", effort: "low" },
    });
  });

  it("returns null when the run config already carries the pick", () => {
    expect(withPick({ custom: { model: "m", effort: "low" } }, { model: "m", effort: "low" })).toBeNull();
    expect(withPick({ custom: { model: "m" } }, { model: "m" })).toBeNull();
  });

  it("keeps other custom keys", () => {
    expect(withPick({ custom: { other: 1, model: "a" } }, { model: "b", effort: "high" })).toEqual({
      custom: { other: 1, model: "b", effort: "high" },
    });
  });

  it("drops a stale effort when the pick has none", () => {
    expect(withPick({ custom: { model: "a", effort: "high" } }, { model: "b" })).toEqual({ custom: { model: "b" } });
  });
});

describe("fetchModelList", () => {
  it("loads /models under the API url", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify(backendBody), { status: 200 }));
    expect(await fetchModelList("http://x/api/langgraph", fetchImpl as unknown as typeof fetch)).toEqual(list);
    expect(fetchImpl).toHaveBeenCalledWith("http://x/api/langgraph/models", expect.anything());
  });

  it("returns null on HTTP errors, HTML and network failures", async () => {
    const failures = [
      async () => new Response("bad gateway", { status: 502 }),
      async () => new Response("<html></html>", { status: 200 }),
      async () => {
        throw new TypeError("network");
      },
    ];
    for (const impl of failures) {
      expect(await fetchModelList("http://x/api/langgraph", vi.fn(impl) as unknown as typeof fetch)).toBeNull();
    }
  });
});
```

- [ ] **Step 3: Run the tests to verify they fail**

Run (in the UI repo): `npx vitest run lib/models.test.ts`
Expected: FAIL, `Failed to resolve import "@/lib/models"`.

- [ ] **Step 4: Write the implementation**

Create `lib/models.ts`:

```ts
// The models the backend lets users pick (GET /models), and how a pick reaches a run:
// composer runConfig.custom, which useStreamRuntime sends as config.configurable.

/** A pickable model, shaped like assistant-ui's ModelOption. */
export type PickableModel = {
  id: string;
  name: string;
  efforts?: readonly { id: string; name: string }[];
};

export type ModelList = { defaultId: string; models: readonly PickableModel[] };

export type ModelPick = { model: string; effort?: string };

/** assistant-ui's composer RunConfig. */
export type RunConfig = { readonly custom?: Record<string, unknown> };

export const PICK_STORAGE_KEY = "model-pick";

const EFFORT_NAMES: Record<string, string> = { low: "Low", medium: "Med", high: "High" };

/** Parses GET /models. Null when the body isn't a model list, so the UI hides the picker. */
export function parseModelList(body: unknown): ModelList | null {
  if (typeof body !== "object" || body === null) return null;
  const { default: defaultId, models } = body as { default?: unknown; models?: unknown };
  if (!Array.isArray(models)) return null;

  const parsed: PickableModel[] = [];
  for (const entry of models) {
    if (typeof entry !== "object" || entry === null) continue;
    const { id, name, efforts } = entry as { id?: unknown; name?: unknown; efforts?: unknown };
    if (typeof id !== "string" || id === "") continue;
    const levels = Array.isArray(efforts) ? efforts.filter((e): e is string => typeof e === "string") : [];
    parsed.push({
      id,
      name: typeof name === "string" && name !== "" ? name : id,
      ...(levels.length > 0 ? { efforts: levels.map((e) => ({ id: e, name: EFFORT_NAMES[e] ?? e })) } : {}),
    });
  }
  if (parsed.length === 0) return null;

  const listed = typeof defaultId === "string" && parsed.some((m) => m.id === defaultId);
  return { defaultId: listed ? (defaultId as string) : parsed[0].id, models: parsed };
}

/** GET /models through the UI's proxy. Null on any failure. */
export async function fetchModelList(apiUrl: string, fetchImpl: typeof fetch = fetch): Promise<ModelList | null> {
  try {
    const response = await fetchImpl(`${apiUrl.replace(/\/$/, "")}/models`, {
      headers: { accept: "application/json" },
    });
    if (!response.ok) return null;
    return parseModelList(await response.json());
  } catch {
    return null;
  }
}

/** The pick to start with: the stored one while the backend still lists it, else the default. */
export function initialPick(list: ModelList, stored: ModelPick | null): ModelPick {
  const model = stored && list.models.some((m) => m.id === stored.model) ? stored.model : list.defaultId;
  const efforts = list.models.find((m) => m.id === model)?.efforts;
  const keep = stored?.model === model && efforts?.some((e) => e.id === stored.effort);
  const effort = keep ? stored!.effort : efforts?.[0]?.id;
  return effort === undefined ? { model } : { model, effort };
}

export function readStoredPick(storage: Pick<Storage, "getItem"> | undefined): ModelPick | null {
  try {
    const raw = storage?.getItem(PICK_STORAGE_KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as { model?: unknown; effort?: unknown } | null;
    if (typeof value?.model !== "string") return null;
    return typeof value.effort === "string" ? { model: value.model, effort: value.effort } : { model: value.model };
  } catch {
    return null;
  }
}

export function storePick(storage: Pick<Storage, "setItem"> | undefined, pick: ModelPick): void {
  try {
    storage?.setItem(PICK_STORAGE_KEY, JSON.stringify(pick));
  } catch {
    // Private mode or a full quota: the pick just isn't remembered.
  }
}

/** The composer run config carrying the pick, or null when it already does. Keeps other keys. */
export function withPick(runConfig: RunConfig, pick: ModelPick): RunConfig | null {
  const custom = runConfig.custom ?? {};
  if (custom.model === pick.model && custom.effort === pick.effort) return null;
  const next: Record<string, unknown> = { ...custom, model: pick.model };
  if (pick.effort === undefined) delete next.effort;
  else next.effort = pick.effort;
  return { ...runConfig, custom: next };
}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `npx vitest run lib/models.test.ts`
Expected: all PASS.

- [ ] **Step 6: Leave uncommitted.**

---

### Task 7: UI — picker in the composer

**Files (UI repo):**
- Create (generated by shadcn): `components/assistant-ui/elements/model-selector.tsx`, `components/assistant-ui/utils/model-selection.ts`, plus any missing `components/ui/*` it depends on (expected: `command.tsx`, `popover.tsx`). `package.json` and `package-lock.json` change as well.
- Create: `lib/use-models.ts`
- Create: `components/assistant-ui/composer-model-selector.tsx`
- Modify: `components/assistant-ui/elements/thread.aui.tsx`, in `ComposerAction` (the line `<ComposerAddAttachment />`, about line 457)

**Interfaces:**
- Consumes from Task 6: `fetchModelList`, `initialPick`, `readStoredPick`, `storePick`, `withPick`, `ModelList`, `ModelPick`.
- Consumes from the registry, in `@/components/assistant-ui/elements/model-selector`: `ModelSelectorRoot` (props `models`, `value`, `onValueChange`, `effort`, `onEffortChange`, `children`), `ModelSelectorTrigger` (`variant`, `size`, `className`), `ModelSelectorContent` (`align`, `searchable`, `className`), and `useModelSelectorContext()`, which returns `{ value, effort }` with the effort already resolved for the selected model.
- Produces: `useModelList(): ModelList | null` and `<ComposerModelSelector />`.

- [ ] **Step 1: Install the props-driven selector**

Run (in the UI repo): `npx shadcn@latest add @assistant-ui/elements-model-selector --yes`
Expected: it creates `components/assistant-ui/elements/model-selector.tsx` and `components/assistant-ui/utils/model-selection.ts`, adds any missing `components/ui` files, and installs dependencies. If it asks to overwrite an existing file, answer **no**.

Check: `git status --short` lists only the new files plus `package.json` and `package-lock.json`.

- [ ] **Step 2: Write the list hook**

Create `lib/use-models.ts`:

```ts
"use client";

import { useEffect, useState } from "react";

import { fetchModelList, type ModelList } from "@/lib/models";

// One fetch per page, shared by every composer. A failed load is forgotten so the next mount retries.
let request: Promise<ModelList | null> | undefined;

/** The models the backend offers. Null until loaded, and null when the load failed (picker hidden). */
export function useModelList(): ModelList | null {
  const [list, setList] = useState<ModelList | null>(null);
  useEffect(() => {
    let live = true;
    request ??= fetchModelList(new URL("/api/langgraph", window.location.href).href).then((next) => {
      if (next === null) request = undefined;
      return next;
    });
    void request.then((next) => live && setList(next));
    return () => {
      live = false;
    };
  }, []);
  return list;
}
```

- [ ] **Step 3: Write the composer picker**

Create `components/assistant-ui/composer-model-selector.tsx`:

```tsx
"use client";

import { useEffect, useState } from "react";
import { useAui, useAuiState } from "@assistant-ui/react";

import {
  ModelSelectorContent,
  ModelSelectorRoot,
  ModelSelectorTrigger,
  useModelSelectorContext,
} from "@/components/assistant-ui/elements/model-selector";
import { initialPick, readStoredPick, storePick, withPick, type ModelList, type ModelPick } from "@/lib/models";
import { useModelList } from "@/lib/use-models";

function localStore(): Storage | undefined {
  try {
    return window.localStorage;
  } catch {
    return undefined;
  }
}

/**
 * Copies the selector's pick into the composer's run config, which useStreamRuntime sends as
 * config.configurable. The prebuilt runtime selector publishes to modelContext instead, which the
 * LangChain runtime doesn't read. Re-applies whenever the composer resets (a new thread clears it).
 */
function PickToRunConfig() {
  const { value, effort } = useModelSelectorContext();
  const aui = useAui();
  const runConfig = useAuiState((s) => s.composer.runConfig);
  useEffect(() => {
    if (value === undefined) return;
    const next = withPick(runConfig, effort === undefined ? { model: value } : { model: value, effort });
    if (next) aui.composer().setRunConfig(next);
  }, [aui, runConfig, value, effort]);
  return null;
}

function Picker({ list }: { list: ModelList }) {
  const [pick, setPick] = useState<ModelPick>(() => initialPick(list, readStoredPick(localStore())));
  const choose = (next: ModelPick) => {
    setPick(next);
    storePick(localStore(), next);
  };
  return (
    <ModelSelectorRoot
      models={list.models}
      value={pick.model}
      onValueChange={(model) => choose({ ...pick, model })}
      effort={pick.effort}
      onEffortChange={(effort) => choose({ ...pick, effort })}
    >
      <PickToRunConfig />
      <ModelSelectorTrigger variant="ghost" size="sm" />
      <ModelSelectorContent align="start" searchable={false} />
    </ModelSelectorRoot>
  );
}

/** Model and thinking-level picker for the composer. Hidden until the backend lists models. */
export function ComposerModelSelector() {
  const list = useModelList();
  return list ? <Picker list={list} /> : null;
}
```

- [ ] **Step 4: Put it in the composer's action row**

In `components/assistant-ui/elements/thread.aui.tsx`:

Add the import next to the other `@/components/assistant-ui/...` imports:

```tsx
import { ComposerModelSelector } from "@/components/assistant-ui/composer-model-selector";
```

In `ComposerAction`, replace the single line:

```tsx
      <ComposerAddAttachment />
```

with:

```tsx
      <div className="flex items-center gap-1">
        <ComposerAddAttachment />
        <ComposerModelSelector />
      </div>
```

- [ ] **Step 5: Type-check, lint and test**

Run (in the UI repo):
- `npx tsc --noEmit` → expected: no errors.
- `npm run lint` → expected: clean. If `oxfmt --check` flags only formatting in the files from Steps 1–4, run `npx oxfmt` on those files and run `npm run lint` again.
- `npm test` → expected: all pass, including `lib/models.test.ts`.

- [ ] **Step 6: Check it in the browser**

1. Start the backend: `.venv/bin/langgraph dev --no-browser --port 2024` (backend repo).
2. Start the UI: `npm run dev` (UI repo). Open `http://localhost:3000`.
3. Confirm the picker shows in the composer with "Gemini 3.7 Flash" and the thinking row Low/Med/High.
4. Pick **Gemini 3.5 Flash-Lite**, then **High**. Send "Reply with one word: ok". In DevTools → Network, the run request body contains `"configurable":{"model":"gemini-3.5-flash-lite","effort":"high"}` (with any other keys the runtime adds).
5. Confirm on the backend which model answered: `curl -s -X POST http://127.0.0.1:2024/threads/search -H 'content-type: application/json' -d '{"limit":1}' | .venv/bin/python -c 'import json,sys; t=json.load(sys.stdin)[0]; print([m.get("response_metadata",{}).get("model_name") for m in t["values"]["messages"] if m["type"]=="ai"])'` → expected: `['gemini-3.5-flash-lite']`.
6. Start a **new thread** and send again **without touching the picker**. The request still carries the pick (Review Focus 4).
7. Reload the page. The picker still shows Flash-Lite / High (localStorage).
8. Regressions:
   - A pinned skill (`/` menu) still adds `pinned_skills` to the run.
   - "Send an email to a@b.c saying hi" still pauses for approval, and approving continues the run.
   - Editing a sent message re-runs on the picked model.
9. Stop the backend: in a terminal, `curl` to it fails with connection refused. The picker is hidden and the page still loads (Review Focus 3).

- [ ] **Step 7: Leave uncommitted, and hand over for review.** Summarize the diff in both repos for the user.

---

## Done when

- Every backend test listed in Task 5 Step 1 passes, and the live script prints `OK`.
- `npx tsc --noEmit`, `npm run lint` and `npm test` pass in the UI repo.
- The browser checks in Task 7 Step 6 all hold.
- Nothing is committed. The user reviews both diffs.
