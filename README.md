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
- Health: `GET /ok` (liveness) and `GET /ok?check_db=1` (also probes Postgres and Redis; the container healthcheck uses this one)
- Metrics: `GET /metrics` (Prometheus, langgraph-api's metric names). `lg_api_num_pending_runs` is the one to autoscale queue workers on; scrape the `queue` replicas for their `lg_api_workers_*` slots.
- Data (threads, runs, checkpoints, long-term memory store) lives in the `pgdata` Docker volume and survives restarts, redeploys and `docker compose down`. It is only deleted by `down -v`. Redis holds nothing that needs a backup.

Set a real `POSTGRES_PASSWORD` for anything that isn't local. Auth is off by default; turn it on for anything shared (see [Authentication](#authentication)).

### Authentication

Custom auth works exactly as on [LangSmith Deployment](https://docs.langchain.com/langsmith/auth): the config's `auth` section points at a `langgraph_sdk.Auth` instance (`"auth": {"path": "./src/langchain_assistant/auth.py:auth"}`).

There are two configs with the same graphs:

- `langgraph.json` (default): no auth, every request is allowed. Use it locally and until an identity provider is set up.
- `langgraph.auth.json`: adds the `auth` section. Turn it on with `LANGGRAPH_CONFIG=/app/langgraph.auth.json` and `AUTH_USERINFO_URL` in `.env`, then `docker compose up -d --build`.

- `@auth.authenticate` runs on every request except `/ok`, `/info`, `/docs` and `/openapi.json`. It can take `request`, `path`, `method`, `path_params`, `query_params`, `headers` and `authorization`.
- The most specific `@auth.on` handler then authorizes each action (`@auth.on.threads.create`, then `@auth.on.threads`, then `@auth.on`). It can add metadata to what's being created, return a metadata filter (`{"owner": id}`, `$eq`, `$contains`, `$or`, `$and`) that limits what the caller sees, or return `False` / raise / fail an `assert` to deny. Runs follow their thread's handlers (`threads.create_run` for new runs). Store handlers rewrite `value["namespace"]`.
- Resources hidden by a filter return 404, as if they didn't exist.
- The graph gets the caller in `config["configurable"]`: `langgraph_auth_user`, `langgraph_auth_user_id` and `langgraph_auth_permissions`.

`src/langchain_assistant/auth.py` authenticates per caller: each request carries the end user's own token in `Authorization: Bearer <token>`, which is checked against the identity provider's OIDC userinfo endpoint (`AUTH_USERINFO_URL`). The user's `sub` becomes their identity. It then uses the docs' single-owner pattern: each user only sees their own threads, runs and store items, and the default assistant is readable by everyone.

There is no shared server key.

## Run in development

```bash
uv run langgraph dev   # in-memory, hot reload, opens LangSmith Studio
```

## Agent server

`src/agent_server/` is a self-hosted server we wrote ourselves. It implements the [LangGraph Agent Server API](https://docs.langchain.com/langsmith/server-api-ref), backed by Postgres and Redis. It runs the graphs listed in `langgraph.json`, so it replaces `langgraph up` / `langgraph build`, which need a LangSmith Enterprise license key.

Any client that talks to `langgraph dev` works unchanged; just point it at the new URL:

```python
from langgraph_sdk import get_client

client = get_client(url="http://localhost:8000", headers={"Authorization": f"Bearer {user_access_token}"})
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
| Assistants | create, get, search, count, patch, delete, graph, schemas, subgraphs, versions, set latest version. One default assistant is created per graph. |
| Threads | create, get, search (`select`, pagination headers), count, patch, delete, copy, state (GET/POST), state at checkpoint, history, TTL |
| Runs | background (`/runs`), `/runs/stream`, `/runs/wait`, `/runs/batch`, list, get, delete, cancel one or many (interrupt/rollback), join, join stream. Works on a thread or stateless. `after_seconds`, `webhook`, `on_disconnect`. `/wait` and `/join` send a newline every 5 s while the run executes, so load balancers don't drop long runs. |
| Crons | create (on a thread or stateless), get, search, count, update, delete. Queue workers start due runs, as the cron's creator. |
| MCP | `POST /mcp` (Streamable HTTP): each assistant is a tool. Turn off with `http.disable_mcp`. |
| A2A | `POST /a2a/{assistant_id}` (JSON-RPC, A2A protocol 1.0): `SendMessage`, `SendStreamingMessage`, `GetTask`, `CancelTask`, `ListTasks`, `GetExtendedAgentCard`, plus the v0.x names `message/send`, `message/stream`, `tasks/get`, `tasks/cancel`. Agent cards at `/a2a/{assistant_id}/.well-known/agent-card.json` and `/.well-known/agent-card.json?assistant_id=`. A context is a thread; a task is the run that started it plus its follow-ups and resumes. Turn off with `http.disable_a2a`. Responses match `langgraph dev` exactly, including the `kind` fields, so with a2a-sdk use the v0.3 transport (`a2a.compat.v0_3.jsonrpc_transport.CompatJsonRpcTransport`); its default v1 client can't parse them, against the official server either. |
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
- **A run keeps failing:** after `BG_JOB_MAX_RETRIES` retries (crashes or shutdowns), it is marked `error` instead of being picked up again, so one bad run can't take down every worker.
- **A run hangs:** after `BG_JOB_TIMEOUT_SECS` it ends with status `timeout`.
- **Graph code blocks the event loop** (sync calls in an async node): leases are renewed from a separate thread with its own Postgres connection, so another worker doesn't take the run over and execute it twice. Still prefer async code: a blocked loop delays every run on that worker.

### Data retention (TTL)

Set in `langgraph.json`, as on [LangSmith Deployment](https://docs.langchain.com/langsmith/configure-ttl):

```json
"checkpointer": {"ttl": {"strategy": "delete", "default_ttl": 43200, "sweep_interval_minutes": 60}},
"store": {"ttl": {"default_ttl": 10080, "refresh_on_read": true, "sweep_interval_minutes": 120}}
```

- **Threads:** a thread expires `default_ttl` minutes after it is created. Queue workers delete expired threads that have no run in flight, with their runs, checkpoints and event log. A request can set its own TTL (`client.threads.create(ttl=...)` / `threads.update(..., ttl=...)`).
- **`keep_latest` is not supported.** The Postgres checkpointer has no safe prune, and deepagents keeps messages in a `DeltaChannel`, so dropping older checkpoints would silently empty them. The server refuses to start with it.
- **Store items** use the store's built-in TTL: `ttl` on put, `refresh_ttl` on get/search.
- Without these sections nothing expires, and data grows forever.

### `langgraph.json` options

Besides `graphs`, `env`, `auth`, `checkpointer.ttl` and `store` (`index`, `ttl`), the server reads:

- `http.configurable_headers`: `{"includes": ["x-*"], "excludes": [...]}`. Request headers matching it are copied into the run's `config["configurable"]`. Without it, none are (only `langsmith-trace`, so traces nest). Credentials never are.
- `http.disable_mcp`, `http.disable_a2a`, `http.disable_webhooks`.
- `webhooks`: `url` policy (`allowed_domains`, `allowed_ports`, `require_https`, `disable_loopback` (default true), `disable_private_ips`, `max_url_length`), `headers` sent with every call, `allowed_fields`. Cloud metadata endpoints, link-local and reserved ranges and `*.svc.cluster.local` are always refused.

### Not supported (yet)

- A2A push notifications and the A2UI extension (both off by default on the official server too).
- The WebSocket transport for event streaming (the default SSE transport works), and the `agent.getTree` / `state.*` / `input.inject` commands.
- Autoscaling. Scale manually with `--scale`; on Kubernetes, scale `queue` on pending runs yourself.
- LangSmith Studio's deployment view. Studio still works against `langgraph dev`, and LangSmith tracing works from the server when you set `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true`.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URI` | set by compose | Postgres connection string |
| `REDIS_URI` | set by compose | Redis connection string |
| `AGENT_SERVER_MODE` | `all` | `api`, `queue` or `all` (see Architecture) |
| `AUTH_USERINFO_URL` | required with `langgraph.auth.json` | Identity provider's OIDC userinfo endpoint, used to verify callers' bearer tokens |
| `LANGGRAPH_CONFIG` | `langgraph.json` | Which config to serve; `langgraph.auth.json` turns on auth |
| `N_JOBS_PER_WORKER` | `10` | Max concurrent runs per queue worker |
| `RUN_LEASE_SECONDS` | `30` | How long a crashed worker's runs wait before another worker takes them |
| `RUN_HEARTBEAT_SECONDS` | `10` | How often workers renew leases and look for expired ones |
| `GRACEFUL_SHUTDOWN_SECONDS` | `30` | Drain time for a stopping worker; keep it below the container's stop grace period |
| `REDIS_MAX_CONNECTIONS` | `500` | Redis pool size per process; each open stream holds one connection |
| `CORS_ALLOW_ORIGINS` | `*` | Comma-separated origins, for browser clients |
| `STREAM_RETENTION_SECONDS` | `300` | How long finished runs stay replayable over `/stream` |
| `RESUME_INTERRUPTED_RUNS` | `true` | Resume runs cut off by a restart |
| `BG_JOB_MAX_RETRIES` | `3` | Times a cut-off run is picked up again before it's marked `error` |
| `BG_JOB_TIMEOUT_SECS` | `86400` | Longest a run may execute; then its status is `timeout` |
| `CRON_SCHEDULER_SLEEP_TIME` | `5` | How often queue workers look for due crons, in seconds |
| `DB_POOL_MAX_SIZE` | `20` | Postgres pool size |
| `LANGGRAPH_API_URL` | unset | Public base URL of the server. A2A agent cards use it (unset: the URL the client called); graphs and webhooks get it as `langgraph_api_url`. Set it when a proxy in front changes the host or scheme |
| `A2A_ALLOWED_TOOL_CALL_RESULTS` | all | Comma-separated tool names whose results A2A history and streams may show |
| `DEFAULT_A2A_ASSISTANT_ID` | none | Assistant served at `/.well-known/agent-card.json` without `?assistant_id=` |

## Layout

- `src/langchain_assistant/agent.py` - deep agent + MCP tools + `docs-researcher` subagent
- `src/langchain_assistant/auth.py` - who can see what (custom auth handlers)
- `src/agent_server/` - self-hosted Agent Server (FastAPI + Postgres + Redis)
  - `api/` HTTP layer: `app.py` (startup, modes, middleware), one router per area (`assistants`, `threads`, `runs`, `streaming` for the v2 protocol, `agent_protocol`, `store`), `run_service.py` (enqueue, cancel, wait)
  - `queue/` run execution: `worker.py` (claim, lease, reaper, drain), `executor.py` (runs one graph, records the outcome)
  - `storage/` persistence: `db.py` (tables and queue queries), `redis.py` (client and key names), `streams.py` (Redis Streams event logs)
  - `wire/` formats: `protocol.py` (v2 event protocol), `state.py` (thread state), `serde.py` (JSON)
  - `auth.py` (custom auth: runs the `langgraph_sdk.Auth` handlers from the config's `auth` section)
  - `config.py`, `graphs.py` (loads the graphs in `langgraph.json`)
- `langgraph.json` - graphs served by both `langgraph dev` and the agent server
- `langgraph.auth.json` - the same, plus custom auth
- `Dockerfile`, `docker-compose.yml`, `deploy/nginx.conf` - production deployment
- `tests/` - integration tests (`docker compose -f tests/compose.yml up -d --wait && uv run pytest`) and multi-replica end-to-end tests (`uv run pytest -m e2e`)
