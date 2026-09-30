# Redis-backed horizontal scaling for the agent server

Date: 2026-09-30 · Status: approved design, pending spec review

## Goal

Run the self-hosted agent server (`src/agent_server/`) as several replicas on Docker Compose, following the official LangGraph Agent Server architecture: Postgres is the only durable store, Redis carries ephemeral signalling and streaming, and API servers and queue workers scale independently.

## Requirements

What the user asked for:

- Use Redis the way the official Agent Server does, because the deployment will scale to multiple replicas soon.
- Target is Docker Compose (one or a few hosts), not Kubernetes.
- Follow the official design where possible.

Carried over from the current server (must not regress):

- The HTTP API is unchanged. `langgraph_sdk`, `useStream` (v2 event protocol) and the UI in `assistant_ui_langchain` keep working without changes.
- Runs interrupted by a crash resume from their last checkpoint.
- At most one run executes per thread at a time, FIFO per thread.
- Stream resume keeps working: `Last-Event-ID` on the legacy runs API, `since` on `/threads/{id}/stream/events`. It must now work when the reconnect lands on a different API replica.

Out of scope: Kubernetes/Helm, autoscaling policies, Redis as the primary queue (the official v0.8 sorted-set queue), crons, webhooks, the distributed runtime.

## Reference: the official design

From the docs (`langsmith/agent-server#task-queue`, `langsmith/data-plane#communication`, `langsmith/agent-server-scale`):

- Deployment modes: *single host* (API server also manages the queue, the default) and *split API and queue* (dedicated queue workers; each tier scales independently).
- Redis stores no user or run data. It is used for: a list that wakes a worker when a run is created (sentinel only, run details are read from Postgres); a string plus pub/sub channel to deliver cancellation to the worker that holds a run; a pub/sub channel over which the worker broadcasts streaming output to any API server with an open `/stream`.
- On non-Kubernetes platforms, split-mode wiring and graceful run draining must be implemented by the operator.

## Architecture

```
            nginx (LB :8000)
        ┌───────┴────────┐
     api ×N          api ×N          HTTP/SSE only
        │   ▲ XREAD
        ▼   │
      Redis    wake list · cancel pub/sub · run/thread event Streams (TTL)
        ▲   │
        │   ▼ BLPOP wake → claim in Postgres
    queue ×M                          N_JOBS_PER_WORKER runs each
        │
     Postgres                         assistants, threads, runs, checkpoints, store
```

One image, three modes via `AGENT_SERVER_MODE`:

| Mode | Serves HTTP | Executes runs | Use |
|---|---|---|---|
| `all` (default) | yes | yes | single host, `python -m agent_server` locally |
| `api` | yes | no | API tier |
| `queue` | only `/ok` | yes | worker tier |

`REDIS_URI` is required in every mode.

## Run lifecycle

### Create (API)

1. Resolve assistant and thread as today. Apply `multitask_strategy`:
   - `reject`: 409 if the thread has a `pending` or `running` run.
   - `interrupt` / `rollback`: cancel each in-flight run with that action (see Cancel).
   - `enqueue`: nothing.
2. In one transaction: `INSERT INTO runs (..., status='pending')` and set the thread to `busy` with the `graph_id` / `assistant_id` metadata patch.
3. `LPUSH agent:wake 1`, then `LTRIM agent:wake 0 999` to keep the list small.

### Claim (queue worker)

Each worker runs `N_JOBS_PER_WORKER` slots. While a slot is free and the worker is not draining:

1. Try one claim:

   ```sql
   UPDATE runs SET status='running', worker_id=%(w)s,
                   lease_until=now() + interval '30 seconds',
                   attempt=attempt+1, updated_at=now()
   WHERE run_id = (
     SELECT r.run_id FROM runs r
     WHERE r.status='pending'
       AND r.created_at = (SELECT min(created_at) FROM runs p
                           WHERE p.thread_id=r.thread_id AND p.status='pending')
       AND NOT EXISTS (SELECT 1 FROM runs x
                       WHERE x.thread_id=r.thread_id AND x.status='running')
     ORDER BY r.created_at
     FOR UPDATE SKIP LOCKED LIMIT 1)
   RETURNING *;
   ```

   A partial unique index `runs_one_running_per_thread ON runs (thread_id) WHERE status='running'` makes one-run-per-thread a database guarantee. A `UniqueViolation` from a concurrent claim is caught and the loop retries immediately.
2. If a run was claimed, check `GET agent:cancel:{run_id}`. If set, finish the run as cancelled without executing. Otherwise start it.
3. If nothing was claimed, `BLPOP agent:wake 5` and loop. The timeout makes wake-ups an optimisation only: a lost signal delays a run by at most 5 s.

### Lease, heartbeat, reaper

- Every 10 s each worker extends `lease_until = now() + 30 s` for all runs it holds (`WHERE worker_id=%s AND status='running'`).
- Every 10 s each worker runs the reaper: runs with `status='running' AND lease_until < now()` are set back to `pending` (`worker_id=NULL`), followed by one `LPUSH agent:wake`. With `RESUME_INTERRUPTED_RUNS=false` they are marked `error` (`ServerRestart`) and their thread is re-synced instead.
- A reclaimed run (`attempt > 1`) resumes from the checkpoint it last wrote. The rule is the one in today's `_resolve_input`: if the latest checkpoint's `metadata.run_id` is this run and `next` is non-empty, pass `None` as input, else use the original input/command.
- Lease and heartbeat intervals are settings: `RUN_LEASE_SECONDS=30`, `RUN_HEARTBEAT_SECONDS=10`.

### Cancel (API)

`cancel(run_id, action)` where `action` is `interrupt` or `rollback`:

1. If the run is `pending`: `UPDATE runs SET status='interrupted' WHERE run_id=%s AND status='pending'`. For `rollback`, delete the run instead. If a row changed, re-sync the thread status and stop.
2. Otherwise `SET agent:cancel:{run_id} <action> EX 3600` and `PUBLISH agent:cancel {run_id}`.
3. Each queue worker keeps one pub/sub subscription on `agent:cancel`. On a message for a run it holds, it reads the action key and cancels the task. Behaviour after that is unchanged: `interrupt` sets status `interrupted`; `rollback` deletes the run's checkpoints and the run.

`cancel(..., wait=true)` and `DELETE /runs/{id}` on an active run wait via Join.

### Join, wait (API)

`/wait`, `/join` and `cancel?wait=true` wait until the run reaches a terminal status. They block on the run's event stream until its end marker, with a Postgres status check every 2 s as a fallback (covers an expired stream or a run that ended while Redis was unavailable). The output is then built from the thread row as today.

For stateless `/runs/wait` with `on_completion=delete`, the thread is gone when the run ends, so the response is taken from the last `values` (or `error`) entry in the run's stream, as today.

### Graceful draining (queue worker)

On SIGTERM:

1. Stop claiming.
2. Wait for in-flight runs up to `GRACEFUL_SHUTDOWN_SECONDS` (default 30, matched by compose `stop_grace_period`), minus a 5 s margin.
3. Cancel whatever is still running, without changing its status, then set those runs back to `pending` with `worker_id=NULL` and `LPUSH agent:wake`, so another worker resumes them right away instead of waiting for the lease to expire.

## Streaming

`streams.py` replaces `broker.py` and the in-memory storage in `protocol.py`. `protocol.py` keeps `Filter`, `is_supported_channel`, `ExtraModes` and `normalize`.

### Legacy per-run stream

- Key `agent:run:{run_id}` (Redis Stream). The worker `XADD`s `{event, data}` for every event, with `MAXLEN ~ 50000`.
- The SSE `id` is the Redis entry id (for example `1727700000000-3`). `Last-Event-ID` is passed back as the `XREAD` start id. `-` or a missing header replays from the start.
- On finish the worker appends `{event: "__end__"}` (never sent to clients) and sets `EXPIRE STREAM_RETENTION_SECONDS`.
- Subscribers loop on `XREAD BLOCK 5000`. On a timeout they send an SSE heartbeat comment. They stop at `__end__`, or when the key is gone and the run is terminal in Postgres.
- `on_disconnect=cancel` cancels through the Cancel path, so it works whichever worker holds the run.

### v2 per-thread event log

- Key `agent:thread:{thread_id}:events` (Redis Stream) and counter `agent:thread:{thread_id}:seq`.
- A Lua script appends atomically:
  1. If the counter is missing, set it to the current time in microseconds, as `ThreadEventLog` does today, so `seq` keeps increasing even after Redis is flushed.
  2. `INCR` the counter to get `seq`.
  3. Build the envelope with that `seq` and `event_id = "{run_id}:{seq}"`.
  4. `XADD key MAXLEN ~ 20000 {seq}-0 method … ns … run … payload …`.
  5. `EXPIRE` both keys with `max(STREAM_RETENTION_SECONDS, 60) * 12`.
- Python serializes the envelope in three pieces: everything before the seq in `event_id`, the part between the two seq positions, and the rest (`method`, `params`). The script concatenates the pieces around the new `seq` before `XADD` and returns `seq`. User data can't collide with a placeholder, and the wire format is unchanged.
- Subscribe with `since`: `XRANGE key ({since}-0 +`, then `XREAD BLOCK 5000` from the last id, applying `Filter` in Python. Without `since`, replay from the start of the retained log, as today.
- `commands` responses report `applied_through_seq` as the current counter value.
- A rollback drops the run's events: `XRANGE` the log and `XDEL` the entries whose `run` field matches. Thread delete removes both keys.

### Connections

Each open SSE connection holds one Redis connection while it blocks. The pool size is `REDIS_MAX_CONNECTIONS` (default 500) per API process.

### Deviation from the official design

The official server relays live output over pub/sub and says it stores no events in Redis. This design uses Redis Streams so that a reconnect to a different API replica can replay missed events. The data is still ephemeral: it has a TTL and a length cap, and nothing is read back from it for durable state.

## Error handling

| Failure | Behaviour |
|---|---|
| Redis unavailable, create run | Run is persisted in Postgres. The wake `LPUSH` failure is logged, not raised. Workers still find the run on their next 5 s poll once Redis returns, or immediately if they are already polling. |
| Redis unavailable, streaming endpoints | 503 `{"detail": "Streaming backend unavailable"}` |
| Redis unavailable, worker | The claim loop keeps going. `BLPOP` errors fall back to `asyncio.sleep(5)`. Event publish errors are logged and the run continues; its result is still in checkpoints and the thread row. |
| Worker killed | Lease expires within 30 s. The reaper re-queues the run, and another worker resumes it from its checkpoint. |
| Postgres unavailable | Server unavailable, as today. |
| `/ok` | Checks Postgres and Redis. Returns 503 if either fails. |

## Code layout

| File | Change |
|---|---|
| `config.py` | Add `mode`, `redis_uri`, `redis_max_connections`, `run_lease_seconds`, `run_heartbeat_seconds`, `graceful_shutdown_seconds` |
| `db.py` | Add columns `worker_id text`, `lease_until timestamptz`, `attempt int DEFAULT 0` (via `ALTER TABLE … ADD COLUMN IF NOT EXISTS`), the partial unique index, and the claim, heartbeat, reap, release and cancel-pending queries |
| `redis_client.py` | New. Creates the `redis.asyncio` client and holds the Lua script. |
| `streams.py` | New. `RunEvents` (per-run stream: publish, close, subscribe) and `ThreadEvents` (v2 log: append, subscribe, drop_run, delete, last_seq) |
| `executor.py` | New. Graph execution moved from `runs.py`: `_resolve_input`, `_stream`, `_stream_protocol`, `_legacy_messages`, `_sync_thread`, `_publish_outcome`, cancellation and rollback handling. Writes to `streams.py`. |
| `queue.py` | New. `QueueWorker`: slots, claim loop, cancel subscription, heartbeat, reaper, drain |
| `runs.py` | Reduced to the API side: `create`, `cancel`, `join`, `thread_state`, `graph_for_thread` |
| `app.py` | Lifespan wires the pieces per mode. Routes use `streams.py`. `/ok` checks Redis. Deduplicate the `/history` operation id. |
| `broker.py` | Deleted |
| `protocol.py` | Storage classes removed; normalization and filters stay |
| `__main__.py` | Unchanged entry point; the mode comes from the environment |
| `pyproject.toml` | Add `redis>=5` |

## Deployment

`docker-compose.yml`:

- `postgres`: unchanged.
- `redis`: `redis:7-alpine`, `--save "" --appendonly no`, with a healthcheck.
- `api`: the image with `AGENT_SERVER_MODE=api`, no host port, a healthcheck.
- `queue`: the image with `AGENT_SERVER_MODE=queue`, `stop_grace_period: 30s`.
- `nginx`: `nginx:alpine` on `${AGENT_SERVER_PORT:-8000}:80`. `resolver 127.0.0.11 valid=5s` with a variable upstream so newly scaled `api` replicas are picked up; `proxy_buffering off`, `proxy_read_timeout 1h`, HTTP/1.1 keep-alive. Config in `deploy/nginx.conf`.

Scale with `docker compose up -d --scale api=3 --scale queue=2`. `N_JOBS_PER_WORKER` applies per queue replica.

The README documents the modes, scaling, the new environment variables, and removes the "no Redis / one replica" limitation.

## Testing

`tests/e2e/` holds:

- the deterministic test graph (fake streaming model; `SLOW`: 10 checkpointed 1.5 s steps; `ASK`: `interrupt()`),
- a compose file running 2 `api` + 2 `queue` + nginx + redis + postgres on port 8100,
- pytest tests using `langgraph_sdk` and `httpx`.

Tests carried over from the manual run (38 checks):

- assistants, threads, history, store
- stream, wait, background run with join, stateless runs, join_stream replay
- multitask reject (checked by status code), interrupt and enqueue; cancel
- human-in-the-loop, legacy and v2
- v2 `run.start` / `stream/events` / `input.respond`
- persistence across restart, SIGKILL resume, graceful restart
- API key and CORS

New multi-replica tests:

1. Start a stream through api-1, then resume it through api-2 using `Last-Event-ID`, and the same for v2 `since`. No gaps or duplicates.
2. `SIGKILL` the worker holding a `SLOW` run. The other worker resumes it within the lease plus the reaper interval, and `steps == [1..10]`.
3. 20 runs enqueued on one thread with 2 workers finish in creation order with no overlap (checked from per-run start and end timestamps in state).
4. Cancel sent through either api stops the run on whichever worker holds it. Also cancel of a pending run.
5. Restart Redis during a `SLOW` run. The run finishes, and a new subscription sees the terminal lifecycle.
6. `docker stop` the worker holding a run. The run is handed back and finished by the other worker without waiting for the lease.
7. 30 concurrent runs on distinct threads spread across both workers, and none is executed twice (`attempt == 1`).

Finally, a real-model smoke test through the user's own stack and the UI's Next.js proxy (`LANGGRAPH_API_URL=http://127.0.0.1:8000`).

## Risks

- **Redis Streams memory.** Bounded by the per-key length caps and TTLs. At team scale this is a few MB.
- **Checkpoint duplication on resume.** A step interrupted mid-way re-executes on resume, the same as today and as the official server. Tool side effects in that step can run twice.
- **Clock skew.** Leases use Postgres `now()` only, so workers' clocks do not matter.
