# Model picker

Date: 2026-10-18 · Status: approved design, pending spec review

Item 1 of the claude.ai-style roadmap. The backend is this repo, run with `langgraph dev`. The UI is `data-agent-assistant-ui`.

## Goal

Users pick which model answers, and how hard it thinks, from the chat composer, the way claude.ai does. Each run uses that model, and so do its subagents.

## Requirements

What the user asked for:

- Models: `gemini-3.5-flash-lite` and `gemini-3.7-flash` on Vertex AI, the provider with a valid key. No other providers for now.
- The backend owns the model list (option A). The UI fetches it, and the backend rejects any model it doesn't list.
- Use prebuilt LangChain and assistant-ui features wherever they exist. Write custom code only for gaps.
- Develop and verify against `langgraph dev`. Don't depend on the custom agent server or on LangSmith.

Must not regress:

- Pinned skills (`pinned_skills` added by the UI proxy), HITL interrupts on `send_email`, store-backed skills and memories, and the async researcher under `langgraph dev`.
- The UI's existing proxy (`app/api/langgraph/[..._path]/route.ts`) and its same-origin checks.

Out of scope:

- Groq and NVIDIA.
- Per-user model access (roadmap item 11).
- A "regenerate with a different model" menu.
- Showing which model wrote each reply.
- Porting to `data-agent`. This spec only notes what porting needs.

## Prebuilt pieces used

| Need | Prebuilt piece | Source |
|---|---|---|
| Swap the model per run | `wrap_model_call` middleware reading runtime context | [Deep Agents: select a model at runtime](https://docs.langchain.com/oss/python/deepagents/models#select-a-model-at-runtime) |
| Same model in the `task` subagent | Override the `general-purpose` subagent | [Deep Agents: override the general-purpose subagent](https://docs.langchain.com/oss/python/deepagents/subagents#override-the-general-purpose-subagent) |
| Serve the model list | `http.app` custom routes in `langgraph.json`. These work under `langgraph dev` on the same port | [Custom routes](https://docs.langchain.com/langsmith/custom-routes) |
| Picker UI with thinking levels | assistant-ui `elements-model-selector` (props-driven: `models`, `value`, `onValueChange`, `effort`, `onEffortChange`) | [Model selector element](https://www.assistant-ui.com/elements/model-selector) |
| Send per-run settings | `runConfig.custom`, which `useStreamRuntime` sends as `config.configurable` | [LangChain runtime](https://www.assistant-ui.com/docs/runtimes/langchain) |

Verified in the installed code:

- **Configurable reaches the context.** When a run carries only `config.configurable`, langgraph-api 0.16 copies it into the runtime context (`context = configurable.copy()`, `langgraph_api/models/run.py`). The middleware can therefore read `request.runtime.context`.
- **The runtime-connected selector doesn't fit.** The `model-selector` registry item publishes its choice through `aui.modelContext`, which `@assistant-ui/react-langchain` ignores (checked in 0.0.33 and in the latest, 0.0.37). It also requires `@assistant-ui/react@^0.15.29`, while the UI has 0.15.25. So the UI uses the props-driven `elements-model-selector` plus a small hook.
- **Custom middleware doesn't reach the default subagent.** deepagents 0.7.23's auto-added general-purpose subagent only inherits custom middleware that replaces one of its default slots (`deepagents/graph.py`, `_gp_inheritable`). The override is therefore needed.
- **The composer keeps its run config.** It survives `send()` and is cleared only by `reset()` (`base-composer-runtime-core.js`). The hook must re-apply it after a reset, for example on a new thread.
- **Both models work** with `thinking_level` set to low, medium and high on Vertex. This was checked live on 2026-10-18.

## Contract between UI and backend

**`GET /models`** (backend), reached by the UI as `GET /api/langgraph/models` through the existing proxy:

```json
{
  "default": "gemini-3.7-flash",
  "models": [
    { "id": "gemini-3.7-flash", "name": "Gemini 3.7 Flash", "efforts": ["low", "medium", "high"] },
    { "id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "efforts": ["low", "medium", "high"] }
  ]
}
```

**Each run** sends `config.configurable = { "model": "<id>", "effort": "low" | "medium" | "high" }`.

Backend rules:

- A missing or unlisted `model` falls back to `default`.
- A missing or unsupported `effort` falls back to `low`, the current `GEMINI_THINKING_LEVEL` default.
- An unknown value never fails a run and never reaches the provider.

## Backend (this repo)

### `src/langchain_assistant/providers/gemini.py`

- `get_model_gemini(model)` builds **one client per model**, cached, so there are exactly two clients. `GEMINI_THINKING_LEVEL` is only the default for calls that don't set their own level.
- Keep loading credentials once.
- Keep every other setting as it is today: `include_thoughts`, `output_version="v1"`, `GEMINI_MAX_TOKENS`, location and project.

### `src/langchain_assistant/models.py` (new)

- `MODELS`: an ordered list of `{id, name, efforts}`, the single source for both `/models` and validation.
- `DEFAULT_MODEL = "gemini-3.7-flash"` and `DEFAULT_EFFORT = "low"`.
- `resolve(model, effort) -> (model_id, effort)` applies the fallback rules.
- `ModelSelectionMiddleware`:
  - It follows the documented `wrap_model_call` pattern and implements both `wrap_model_call` and `awrap_model_call`, because runs are async.
  - It reads `model` and `effort` from `request.runtime.context`, resolves them, and calls the handler with `request.override(model=get_model_gemini(model_id), model_settings={..., "thinking_level": effort})`. The thinking level goes with each call (`ChatGoogleGenerativeAI` accepts `thinking_level` per call), so it needs no client of its own.
- `ModelContext`: a `TypedDict` (`total=False`) with `model` and `effort`, passed as `context_schema` so `/assistants/{id}/schemas` describes it.

### `src/langchain_assistant/agent.py`

- **Base model:** `model=get_model_gemini(DEFAULT_MODEL)`. Summarization and anything else that uses the base model keeps the default.
- **Main agent:** add `ModelSelectionMiddleware()` to `_middleware()`.
- **Context schema:** pass `context_schema=ModelContext`.
- **Subagents:**
  - Add a `general-purpose` override built from deepagents' `GENERAL_PURPOSE_SUBAGENT` (same name, description and prompt), with `middleware=[ModelSelectionMiddleware()]` and the same skills sources as the main agent.
  - The async researcher entries stay as they are.

### `src/langchain_assistant/webapp.py` (new) and `langgraph.json`

- A FastAPI `app` with `GET /models`, built from `MODELS` and `DEFAULT_MODEL`.
- `langgraph.json` gets `"http": { "app": "./src/langchain_assistant/webapp.py:app" }`.
- `langgraph.auth.json` gets the same entry. Custom routes stay unauthenticated, which is fine because the list isn't secret. `enable_custom_route_auth` is left for item 11.

## UI (`data-agent-assistant-ui`)

1. **Install** the props-driven picker: `npx shadcn@latest add @assistant-ui/elements-model-selector`. This adds `components/assistant-ui/elements/model-selector.tsx` and `utils/model-selection.ts`.
2. **`lib/use-models.ts` (new):**
   - Fetches `/api/langgraph/models` once and caches it for the page.
   - Maps `efforts` to the selector's `{ id, name }` levels.
   - On failure it hides the picker. Runs then go out with no `model` and the backend uses its default.
3. **`components/assistant-ui/composer-model-selector.tsx` (new):**
   - Holds the selected `model` and `effort`, starting from localStorage (wrapped in try/catch) or the backend's `default`.
   - It assembles the selector from the registry's building blocks, as the prebuilt runtime `ModelSelector` does. Where the prebuilt child publishes to `modelContext`, ours writes `composer.setRunConfig({ custom: { model, effort } })`.
   - It writes both when the selection changes and whenever the composer's run config no longer matches (after `reset()`).
   - It keeps any other `custom` keys already present.
   - The pure logic (parsing, the starting pick, storage, merging the run config) lives in `lib/models.ts`, where vitest can test it.
4. **Composer:** render the picker in the composer's action row, next to the attachment button.
5. **Edit composer:** no change. When editing starts, it copies the main composer's run config (`setRunConfig({ ...runtime.composer.runConfig })` in `default-edit-composer-runtime-core.js`), so an edited message uses the currently selected model.
6. **Regenerate:** no change. `useStreamRuntime` already reuses each message's recorded run config.

## Testing

Backend unit tests, `tests/test_model_selection.py`:

- `resolve` handles unknown and missing models and efforts.
- The middleware swaps the model from the context (fake handler, checks the overridden model), and does the same through the async path.
- `GET /models` returns the contract, tested with FastAPI `TestClient`.
- `make_graph()` has a `general-purpose` subagent that carries `ModelSelectionMiddleware`.

`langgraph dev` check, with real Vertex calls:

- One run with `configurable.model = gemini-3.5-flash-lite` and one with `gemini-3.7-flash`. Each final AI message's `response_metadata["model_name"]` must match.
- A run that delegates through `task`: the subagent's model must match too.
- A run with `model = "nope"` must answer with the default model.

UI:

- vitest tests for `lib/models.ts`: list mapping, fetch failure, localStorage restore, re-applying after a reset, other `custom` keys kept.
- A manual browser check against `langgraph dev`: switch the model, send, confirm the run's `configurable` in the request.

Following the repo's verification scope, no Docker and no agent-server suite.

## Porting to `data-agent`

Copy `ModelSelectionMiddleware`, the registry, the general-purpose override and the `/models` route. The UI needs no further changes, as long as production serves `/models` behind the same proxy path.

## Risks to check during implementation

- **Context in the subagent:** that the `task` subagent sees the parent's runtime context. If it doesn't, the override passes the selection through explicitly.
- **Skills in the overridden subagent:** that it keeps today's skills and tools. Compare the tool list before and after.
- **`http.app` under `langgraph dev`:** that it doesn't shadow any built-in route. `/models` isn't a built-in path.
