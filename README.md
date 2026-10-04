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
docker compose up -d --scale api=3 --scale queue=2   # scale out
```

- API: http://localhost:8000, served by nginx in front of the `api` replicas (change with `AGENT_SERVER_PORT`)
- Health check: `GET /ok` (checks Postgres and Redis)
- Data (threads, runs, checkpoints, long-term memory store) lives in the `pgdata` Docker volume and survives restarts, redeploys and `docker compose down`. It is only deleted by `down -v`. Redis holds nothing that needs a backup.

For anything that isn't local, set `AGENT_SERVER_API_KEY` in `.env` and a real `POSTGRES_PASSWORD`. Clients then send the key in the `x-api-key` header, or as `Authorization: Bearer <key>`.

## Run in development

```bash
uv run langgraph dev   # in-memory, hot reload, opens LangSmith Studio
```

## Agent server

`src/agent_server/` is a self-hosted server we wrote ourselves. It implements the [LangGraph Agent Server API](https://docs.langchain.com/langsmith/server-api-ref), backed by Postgres and Redis. It runs the graphs listed in `langgraph.json`, so it replaces `langgraph up` / `langgraph build`, which need a LangSmith Enterprise license key.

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

### Architecture

It follows the [official Agent Server](https://docs.langchain.com/langsmith/agent-server#task-queue) split between API servers and queue workers. One image runs in one of three modes (`AGENT_SERVER_MODE`):

| Mode | Serves the API | Executes runs | Used for |
|---|---|---|---|
| `api` | yes | no | the `api` service; scale on request volume |
| `queue` | only `/ok` | yes, up to `N_JOBS_PER_WORKER` at a time | the `queue` service; scale on pending runs |
| `all` (default) | yes | yes | a single process, e.g. `uv run agent-server` locally |

- **Postgres** is the only durable store and is also the run queue. A worker claims a run atomically, oldest first. A unique index ensures a thread never has two runs executing at once, across all replicas.
- **Redis** carries only ephemeral data:
  - a list that wakes idle workers when a run is created,
  - a pub/sub channel for cancels,
  - Redis Streams holding each run's and each thread's recent events.
- **Streams and reconnects:** because events live in Redis Streams, a client can reconnect to any `api` replica and resume. The legacy runs API resumes with `Last-Event-ID`; `useStream` resumes with `since`. The official server uses pub/sub for live output instead, so it can't replay missed events to a different replica.

**Durability:** runs are written to Postgres before they execute.
- **A worker dies:** workers renew a lease on their runs every `RUN_HEARTBEAT_SECONDS`. If a worker crashes, its lease expires after `RUN_LEASE_SECONDS`, and another worker resumes the run from its last checkpoint.
- **A worker stops normally** (`docker compose stop`, a redeploy, scaling down): it finishes what it can within `GRACEFUL_SHUTDOWN_SECONDS` and hands the rest back to the queue immediately.
- To mark cut-off runs as `error` instead of resuming them, set `RESUME_INTERRUPTED_RUNS=false`.

### Not supported (yet)

- Crons, webhooks, `threads/copy`, custom auth handlers (`auth` in `langgraph.json`) and TTLs.
- The WebSocket transport for event streaming (the default SSE transport works), and the `agent.getTree` / `state.*` / `input.inject` commands.
- Autoscaling. Scale manually with `--scale`; on Kubernetes, scale `queue` on pending runs yourself.
- LangSmith Studio's deployment view. Studio still works against `langgraph dev`, and LangSmith tracing works from the server when you set `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true`.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URI` | set by compose | Postgres connection string |
| `REDIS_URI` | set by compose | Redis connection string |
| `AGENT_SERVER_MODE` | `all` | `api`, `queue` or `all` (see Architecture) |
| `AGENT_SERVER_API_KEY` | none | Require this API key on every endpoint except `/ok` and `/info` |
| `LANGGRAPH_CONFIG` | `langgraph.json` | Which graphs to serve |
| `N_JOBS_PER_WORKER` | `10` | Max concurrent runs per queue worker |
| `RUN_LEASE_SECONDS` | `30` | How long a crashed worker's runs wait before another worker takes them |
| `RUN_HEARTBEAT_SECONDS` | `10` | How often workers renew leases and look for expired ones |
| `GRACEFUL_SHUTDOWN_SECONDS` | `30` | Drain time for a stopping worker; keep it below the container's stop grace period |
| `REDIS_MAX_CONNECTIONS` | `500` | Redis pool size per process; each open stream holds one connection |
| `CORS_ALLOW_ORIGINS` | `*` | Comma-separated origins, for browser clients |
| `STREAM_RETENTION_SECONDS` | `300` | How long finished runs stay replayable over `/stream` |
| `RESUME_INTERRUPTED_RUNS` | `true` | Resume runs cut off by a restart |
| `DB_POOL_MAX_SIZE` | `20` | Postgres pool size |

## Layout

- `src/langchain_assistant/agent.py` - deep agent + MCP tools + `docs-researcher` subagent
- `src/agent_server/` - self-hosted Agent Server (FastAPI + Postgres + Redis)
  - `api/` HTTP layer: `app.py` (startup, modes, middleware), one router per area (`assistants`, `threads`, `runs`, `streaming` for the v2 protocol, `agent_protocol`, `store`), `run_service.py` (enqueue, cancel, wait)
  - `queue/` run execution: `worker.py` (claim, lease, reaper, drain), `executor.py` (runs one graph, records the outcome)
  - `storage/` persistence: `db.py` (tables and queue queries), `redis.py` (client and key names), `streams.py` (Redis Streams event logs)
  - `wire/` formats: `protocol.py` (v2 event protocol), `state.py` (thread state), `serde.py` (JSON)
  - `config.py`, `graphs.py` (loads the graphs in `langgraph.json`)
- `langgraph.json` - graphs served by both `langgraph dev` and the agent server
- `Dockerfile`, `docker-compose.yml`, `deploy/nginx.conf` - production deployment
- `tests/` - integration tests (`docker compose -f tests/compose.yml up -d --wait && uv run pytest`) and multi-replica end-to-end tests (`uv run pytest -m e2e`)
