# Handoff: model picker (backend)

**Repo:** `data-agent` (production backend).
**UI:** done in `data-agent-assistant-ui`, branch `feat/model-picker` (commit `eae574f`, based on `main` with login enabled). The UI sends exactly what's described below and hides the picker until the backend serves `/models`.

Users pick a model and a thinking level in the chat composer, the way claude.ai does. Every model call in the run uses that pick, including the `task` subagent. This was built and checked in `langchain_assistant` with `langgraph dev`. This document carries it to `data-agent`.

## What the UI expects

**1. `GET /models`.** The UI calls `GET /api/langgraph/models`, and its proxy forwards it to `GET /models` on the backend:

```json
{
  "default": "gemini-3.7-flash",
  "models": [
    { "id": "gemini-3.7-flash", "name": "Gemini 3.7 Flash", "efforts": ["low", "medium", "high"] },
    { "id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "efforts": ["low", "medium", "high"] }
  ]
}
```

- `efforts` is optional per model; leave it out and the UI hides the thinking row for that model.
- If the route is missing or returns anything else, the UI hides the picker and runs go out without a pick.

**2. Every run carries `config.configurable = { "model": "<id>", "effort": "low" | "medium" | "high" }`.** This covers new messages, edits, regenerates and interrupt resumes (approve/edit/reject).

**3. The backend owns the list.**
- An unlisted or missing `model` falls back to `default`.
- An unsupported or missing `effort` falls back to `"low"`.
- Junk values (lists, numbers, empty strings) fall back too, and never fail a run.
- The client-supplied string never reaches the provider.

## What to change

### 1. One Gemini client per model

Cache one `ChatGoogleGenerativeAI` per model id, so two models means two clients. Don't create a client per thinking level: `ChatGoogleGenerativeAI` accepts `thinking_level` on each call (it reads the call-time kwarg, and that wins over the field).

```python
@cache
def get_model_gemini(model: str) -> ChatGoogleGenerativeAI:
    """One client per Gemini model, created once so all runs share its HTTP connection pool."""
    credentials = _credentials()
    return ChatGoogleGenerativeAI(
        model=model,
        vertexai=True,
        project=os.getenv("GOOGLE_CLOUD_PROJECT", credentials.project_id),
        location=os.getenv("GEMINI_LOCATION", "global"),
        credentials=credentials,
        # Default thinking depth for calls that don't set their own.
        thinking_level=os.getenv("GEMINI_THINKING_LEVEL", "low"),
        include_thoughts=True,  # thought summaries come back as {"type": "reasoning"} blocks
        output_version="v1",
        max_output_tokens=int(os.getenv("GEMINI_MAX_TOKENS", "16384")),
    )
```

### 2. Model list and middleware (`models.py`)

This uses the documented pattern from the Deep Agents docs, [Select a model at runtime](https://docs.langchain.com/oss/python/deepagents/models#select-a-model-at-runtime): a `wrap_model_call` middleware that reads the pick from the runtime context.

```python
EFFORTS = ["low", "medium", "high"]
MODELS: list[dict[str, Any]] = [
    {"id": "gemini-3.7-flash", "name": "Gemini 3.7 Flash", "efforts": EFFORTS},
    {"id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "efforts": EFFORTS},
]
DEFAULT_MODEL = "gemini-3.7-flash"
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
    """Runs each model call on the user's pick: the model's client, with its thinking level."""

    def __init__(self, get_model: Callable[[str], BaseChatModel] | None = None) -> None:
        super().__init__()
        self._get_model = get_model  # injectable for tests

    def _with_pick(self, request: ModelRequest) -> ModelRequest:
        context = request.runtime.context if request.runtime is not None else None
        pick = context if isinstance(context, dict) else {}
        model_id, effort = resolve(pick.get("model"), pick.get("effort"))
        get_model = self._get_model or get_model_gemini
        return request.override(
            model=get_model(model_id),
            model_settings={**request.model_settings, "thinking_level": effort},
        )

    def wrap_model_call(self, request, handler):
        return handler(self._with_pick(request))

    async def awrap_model_call(self, request, handler):  # runs are async on the server
        return await handler(self._with_pick(request))
```

The `isinstance` checks matter: `["x"] in dict` raises `TypeError`, and nothing on the server type-checks the context.

### 3. Agent wiring

```python
def general_purpose_subagent(model_selection: ModelSelectionMiddleware) -> SubAgent:
    """deepagents' default `task` subagent with the user's pick applied."""
    return {
        **GENERAL_PURPOSE_SUBAGENT,          # from deepagents.middleware.subagents
        "middleware": [model_selection],
        "skills": SKILLS_SOURCES,            # same skills sources as the main agent
        "interrupt_on": INTERRUPT_ON,        # same HITL config as the main agent
    }

create_deep_agent(
    model=get_model_gemini(DEFAULT_MODEL),   # the base model, used when nothing is picked
    middleware=[..., ModelSelectionMiddleware()],
    subagents=[general_purpose_subagent(ModelSelectionMiddleware()), *other_subagents],
    context_schema=ModelContext,
    interrupt_on=INTERRUPT_ON,
    ...
)
```

- **Why the override is needed:** deepagents (0.7.23) gives the general-purpose subagent it adds itself only the custom middleware that replaces one of its default slots (`_gp_inheritable` in `deepagents/graph.py`). `ModelSelectionMiddleware` isn't one of them, so without the override, delegated work always runs on the default model. The override keeps the default's name, description and prompt, and inherits tools, base model and permissions like the default does.
- **Your own subagents:** if `data-agent` defines other synchronous subagents, add `ModelSelectionMiddleware()` to each one's `middleware`.

### 4. The `/models` route

```python
# webapp.py
app = FastAPI()

@app.get("/models")
def list_models() -> dict:
    return {"default": DEFAULT_MODEL, "models": MODELS}
```

```json
// langgraph.json (and the auth variant, if you have one)
"http": { "app": "./src/<package>/webapp.py:app" }
```

- `http.app` routes are served next to the agent API (docs: [Custom routes](https://docs.langchain.com/langsmith/custom-routes)) and work under `langgraph dev` too.
- They are **not** authenticated by default. That's fine for a model list. To put them behind the same auth, set `"http": {"enable_custom_route_auth": true}`; per-user model access is the obvious next step.

## Things that will bite you

1. **Context only gets filled from configurable when the request has no `context`.** langgraph-api 0.16 does `context = configurable.copy()` only when the request carries no `context` (`langgraph_api/models/run.py`). If anything between the UI and the agent sends `context`, put `model` and `effort` in it as well.
2. **`context_schema` filters the context.** With `ModelContext` as the schema, the runtime context holds only `model` and `effort`. Check whether `data-agent` reads anything else from `runtime.context`; `config.configurable` itself is unchanged.
3. **Custom agent servers.** If `data-agent` runs on the self-hosted agent server from `langchain_assistant` (`src/agent_server/`) instead of langgraph-api:
   - That server doesn't copy configurable into the context yet (`queue/executor.py`).
   - It doesn't mount `http.app`.
   - Both need adding there, or the picker stays hidden and every run uses the default.
4. **Interrupt resumes:** `@assistant-ui/react-langchain` forgets the run config once a new thread gets its id. The UI branch therefore passes the pick explicitly on approve/reject, and the backend needs no change for this.
5. **Don't trust the model's self-report.** Asked "what model are you?", Gemini Flash-Lite answered "made by Anthropic". Check `response_metadata["model_name"]` on the AI message instead.

## Tests to port

Copy them from `langchain_assistant/tests/` (uncommitted on branch `feat/redis-scaling`) and adapt the imports.

**`test_model_selection.py`:**
- `resolve` with valid ids, `None`, `""`, unknown ids, unsupported efforts, and unhashable junk (`["x"]`, `{}`, `42`).
- The middleware sync and async paths: right client, `thinking_level` in `model_settings`, other `model_settings` kept, default when there's no pick.
- **The end-to-end subagent test.** A real `create_deep_agent` with a tool-calling fake model, which calls `task`. It asserts that the main agent, then the subagent, then the main agent again all use the picked model. This test proved the runtime context reaches the subagent; keep it.
- The general-purpose override matches deepagents' default plus the middleware.

**`test_gemini_provider.py`:** one client per model, and the default thinking level from the environment.

**`test_models_route.py`:** `GET /models` with FastAPI `TestClient`, and the config files mount the route.

## How to verify

1. Run the unit tests above.
2. Start the server and check `curl /models`; it should return the JSON from "What the UI expects".
3. Live run check with `langgraph_sdk`: stream with `stream_mode="updates"` and `stream_subgraphs=True`, and collect `response_metadata.model_name` from each model reply:
   - `{"model": "gemini-3.5-flash-lite"}` → every reply says `gemini-3.5-flash-lite`.
   - `{"model": "nope", "effort": "max"}` → `gemini-3.7-flash`.
   - A prompt that makes the agent call `task` → the subagent replies (namespace `tools:<id>`) are also on the pick.
4. Thinking level: one client, `low` then `high` → more reasoning tokens on `high`. In testing that was 112 versus 213 on `gemini-3.7-flash`.
5. With the UI branch: pick Flash-Lite + High and send. The run request body carries `"configurable":{"model":"gemini-3.5-flash-lite","effort":"high"}`, including after **New Thread**, on edit, on regenerate and on HITL approve.

## Out of scope

- Other providers.
- Per-user model access.
- "Regenerate with a different model".
- Showing which model wrote each reply.
- Telling the model its own name in the system prompt.
