# LangChain Assistant

A [Deep Agent](https://docs.langchain.com/oss/python/deepagents/overview) that answers LangChain / LangGraph / LangSmith questions using the official docs MCP server (`https://docs.langchain.com/mcp`).

## Setup

```bash
uv sync
cp .env.example .env   # then set NVIDIA_API_KEY (and optionally LANGSMITH_API_KEY)
```

## Run in production (Docker, persistent)

```bash
docker compose up -d --build
```

- API: http://localhost:8000 (change with `AGENT_SERVER_PORT`)
- Health check: `GET /ok`
- Data (threads, checkpoints, long-term memory store) lives in the `pgdata` Docker volume and survives restarts, redeploys and `docker compose down`. It is only deleted by `down -v`.

For anything that isn't local, set `AGENT_SERVER_API_KEY` in `.env` and a real `POSTGRES_PASSWORD`. Clients then send the key in the `x-api-key` header, or as `Authorization: Bearer <key>`.

## Run in development

```bash
uv run langgraph dev   # in-memory, hot reload, opens LangSmith Studio
```

## Agent server

`src/agent_server/` is a self-hosted server we wrote ourselves. It implements the [LangGraph Agent Server API](https://docs.langchain.com/langsmith/server-api-ref) and is backed by Postgres. It runs the graphs listed in `langgraph.json`, so it replaces `langgraph up` / `langgraph build`, which need a LangSmith Enterprise license key.

Any client that talks to `langgraph dev` works unchanged; just point it at the new URL:

```python
from langgraph_sdk import get_client

client = get_client(url="http://localhost:8000", api_key="<AGENT_SERVER_API_KEY>")
thread = await client.threads.create()
async for part in client.runs.stream(
    thread["thread_id"], "langchain_assistant",
    input={"messages": [{"role": "user", "content": "How do I add memory to a LangGraph agent?"}]},
    stream_mode=["values", "messages-tuple"],
):
    print(part.event, part.data)
```

The same applies to `useStream` from `@langchain/langgraph-sdk/react` and to [Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui). You can pass the graph name (`langchain_assistant`) or its assistant UUID as the assistant id.

### What's supported

| Area | Endpoints |
|---|---|
| Assistants | create, get, search, count, patch, delete, graph, schemas. One default assistant is created per graph. |
| Threads | create, get, search, count, patch, delete, state (GET/POST), state at checkpoint, history |
| Runs | background (`/runs`), `/runs/stream`, `/runs/wait`, list, get, delete, cancel (interrupt/rollback), join, join stream. Works on a thread or stateless. |
| Streaming (legacy runs API) | `values`, `updates`, `messages-tuple`, `messages` (legacy), `custom`, `debug`, `tasks`, `checkpoints`, `events`, subgraphs. Clients can reconnect with `Last-Event-ID`. |
| Event streaming protocol (what `useStream` in `@langchain/react` ≥ 1.0 uses) | `POST /threads/{id}/stream/events` (SSE with channel/namespace filters, `since` resume) and `POST /threads/{id}/commands` (`run.start`, `input.respond`). Channels: `values`, `messages` (content blocks), `tools`, `lifecycle`, `input`, `checkpoints`, `updates`, `custom`. |
| Human-in-the-loop | `interrupt()` + `Command(resume=...)`, `interrupt_before`/`interrupt_after` |
| Multitask | `enqueue` (default), `reject`, `interrupt`, `rollback` |
| Store | put, get, delete, search, namespaces. Semantic search is available through `store.index` in `langgraph.json`. |
| [Agent Protocol](https://github.com/langchain-ai/agent-protocol) aliases | `/agents/*`, `/runs/search`, `/runs/{run_id}` (get, delete, wait, stream, cancel) |

**Durability:** runs are recorded in Postgres before they execute. If the container is stopped or crashes mid-run, it resumes that run from its last checkpoint on the next start. To mark such runs as `error` instead, set `RESUME_INTERRUPTED_RUNS=false`.

### Not supported (yet)

- Crons, webhooks, `threads/copy`, custom auth handlers (`auth` in `langgraph.json`) and TTLs.
- The WebSocket transport for event streaming (the default SSE transport works), and the `agent.getTree` / `state.*` / `input.inject` commands.
- Horizontal scaling: run **one** `agent-server` replica. Per-thread locking and live stream buffers are in-process, so there is no Redis. One replica runs up to `N_JOBS_PER_WORKER` (default 10) runs concurrently. If you outgrow that, the next step is Postgres advisory locks plus Redis pub/sub for streams.
- LangSmith Studio's deployment view. Studio still works against `langgraph dev`, and LangSmith tracing works from the server when you set `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true`.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URI` | set by compose | Postgres connection string |
| `AGENT_SERVER_API_KEY` | none | Require this API key on every endpoint except `/ok` and `/info` |
| `LANGGRAPH_CONFIG` | `langgraph.json` | Which graphs to serve |
| `N_JOBS_PER_WORKER` | `10` | Max concurrent runs |
| `CORS_ALLOW_ORIGINS` | `*` | Comma-separated origins, for browser clients |
| `STREAM_RETENTION_SECONDS` | `300` | How long finished runs stay replayable over `/stream` |
| `RESUME_INTERRUPTED_RUNS` | `true` | Resume runs cut off by a restart |
| `DB_POOL_MAX_SIZE` | `20` | Postgres pool size |

## Layout

- `src/langchain_assistant/agent.py` - deep agent + MCP tools + `docs-researcher` subagent
- `src/agent_server/` - self-hosted Agent Server (FastAPI + Postgres)
  - `app.py` HTTP routes · `runs.py` run queue & execution · `db.py` schema & queries · `broker.py` SSE fan-out · `graphs.py` graph loading
- `langgraph.json` - graphs served by both `langgraph dev` and the agent server
- `Dockerfile`, `docker-compose.yml` - production deployment
