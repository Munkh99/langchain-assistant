# Redis Scaling Implementation Plan

> **For agentic workers:** Executed natively (superpowers:executing-plans) at the user's request. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the agent server into scalable `api` and `queue` tiers coordinated through Redis, with Postgres as the only durable store.

**Architecture:** Postgres run queue with atomic claims, leases and a reaper. Redis carries the wake list, cancel pub/sub, and per-run and per-thread event Streams. nginx load-balances the API replicas.

**Tech Stack:** Python 3.12, FastAPI, psycopg 3, redis-py asyncio (`redis>=5`), langgraph, pytest + pytest-asyncio, Docker Compose, nginx.

**Spec:** `docs/superpowers/specs/2026-09-30-redis-scaling-design.md`

## Global Constraints

- HTTP API and wire formats unchanged. `langgraph_sdk`, `useStream` v2 and the UI must work without changes.
- Postgres is the only durable store. Redis data is ephemeral: TTLs and length caps.
- One running run per thread, enforced by `runs_one_running_per_thread`. FIFO per thread.
- `AGENT_SERVER_MODE` is `all` (default), `api` or `queue`. `REDIS_URI` is required.
- Leases use Postgres `now()` only. Defaults: `RUN_LEASE_SECONDS=30`, `RUN_HEARTBEAT_SECONDS=10`, `GRACEFUL_SHUTDOWN_SECONDS=30`.

## Review Focus

1. **Server upgraded while old-style runs are `running`** (no `lease_until`). The reaper must treat a NULL lease as expired, so those runs resume.
2. **Several replicas starting at once** and running migrations concurrently. Guard them with an advisory lock.
3. **A worker loses its lease but keeps running** (event loop stalled). `finish_run` fences on `worker_id` so it can't overwrite the new owner's result.
4. **Cancel arrives while a run is being claimed.** The worker checks the cancel key after claiming, so the cancel is never lost.
5. **Stream subscriber arrives after the run ended and the key expired.** The subscriber finishes via the Postgres status check instead of hanging.

---

### Task 1: Dependencies, config, Redis client, test infrastructure
**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `src/agent_server/config.py`
- Create: `src/agent_server/redis_client.py`, `tests/compose.yml`, `tests/conftest.py`, `tests/graphs/test_graph.py`, `tests/test_config.py`

**Produces:**
- Settings fields `mode`, `redis_uri`, `redis_max_connections`, `run_lease_seconds`, `run_heartbeat_seconds`, `graceful_shutdown_seconds`
- `create_redis(uri, max_connections) -> Redis`, `WAKE_KEY`, `CANCEL_CHANNEL`, `cancel_key(run_id)`
- Fixtures `db`, `redis`, `stack`

- [ ] Write failing tests: missing `REDIS_URI` raises, an invalid mode raises, defaults are correct.
- [ ] Implement, lock deps (uv in Docker), `pip install` into `.venv`. Tests pass. Commit.

### Task 2: Postgres queue queries
**Files:** Modify `src/agent_server/db.py`. Test `tests/test_db_queue.py`.

**Produces:**
- `migrate()`, `setup_lock()`
- `create_run(..., graph_id)`, which also marks the thread busy in the same transaction
- `claim_run(worker_id, lease_seconds) -> dict | None`
- `heartbeat(worker_id, lease_seconds)`
- `reap_expired() -> list[dict]`, `fail_expired(error) -> list[dict]`
- `release_runs(worker_id, run_ids)`
- `finish_run(run_id, worker_id, status, error) -> bool`
- `cancel_pending(run_id) -> dict | None`, `delete_pending(run_id) -> dict | None`

- [ ] Write failing tests:
  - claim follows FIFO order
  - a second run on the same thread is not claimable while the first runs
  - concurrent claims from 5 workers on 1 thread yield exactly 1 run
  - an expired lease is reaped, and a NULL lease counts as expired
  - `finish_run` fences on `worker_id`
  - `cancel_pending` only touches pending runs
- [ ] Implement. Tests pass. Commit.

### Task 3: Redis event streams
**Files:**
- Create `src/agent_server/streams.py`. Test `tests/test_streams.py`.
- Modify `src/agent_server/protocol.py` to remove the in-memory storage.

**Produces:**
- `RunEvents`: `publish`, `close`, `subscribe(run_id, after, done)` yielding `(entry_id, event, data) | None`, `entries`, `delete`
- `ThreadEvents`: `append`, `subscribe(thread_id, flt, since)` yielding `ThreadEvent | None`, `last_seq`, `drop_run`, `delete`

- [ ] Write failing tests:
  - run events: replay from the start, resume after an id, end marker stops the subscriber, a `done()` callback ends an orphaned subscriber
  - thread events: seq is strictly increasing and matches the envelope, `since` resume works, filters apply, `drop_run` works
- [ ] Implement with a Lua append. Tests pass. Commit.

### Task 4: Executor
**Files:** Create `src/agent_server/executor.py` (moved from `runs.py`). Test `tests/test_executor.py`.

**Produces:**
- `Executor(db, graphs, run_events, thread_events)`, with `execute(run, worker_id, take_cancel_action)` and `resync_thread(thread_id, error=None)`
- `sync_thread(db, thread_id, graph, error)`, `build_config` (moved)

- [ ] Write failing tests:
  - a claimed run succeeds and its events land in the Streams
  - a v2 run writes to the thread log
  - an interrupt produces `input.requested`
  - cancel with `interrupt` leaves the run interrupted
  - cancel with `rollback` deletes it
  - a shutdown cancel re-raises and leaves the run `running`
  - a lost lease doesn't overwrite status
- [ ] Implement. Tests pass. Commit.

### Task 5: Queue worker
**Files:** Create `src/agent_server/queue.py`. Test `tests/test_queue.py`.

**Produces:** `QueueWorker(db, redis, executor, settings)` with `start()`, `stop(grace_seconds)` and `worker_id`.

- [ ] Write failing tests:
  - runs pending before the worker starts get executed
  - 2 in-process workers on 10 runs on 1 thread never overlap and keep FIFO order
  - an expired lease from a dead worker is resumed without repeating steps
  - a cancel over pub/sub stops the run
  - a cancel key set before the claim cancels the run without executing it
  - `stop()` releases unfinished runs to `pending`
- [ ] Implement. Tests pass. Commit.

### Task 6: API side and app wiring
**Files:**
- Modify `src/agent_server/runs.py` (becomes `RunService`) and `src/agent_server/app.py`
- Delete `src/agent_server/broker.py`
- Test `tests/test_app.py`: ASGI in-process, mode `all`, test graph

**Produces:** `RunService.create`, `cancel`, `join`, `is_active`, `thread_state`, `graph_for_thread`; modes; `/ok` checks Redis; a `RedisError` becomes 503; queue mode serves only `/ok`.

- [ ] Write failing tests:
  - SDK-level: stream, wait, join, cancel, HITL, v2 commands and events
  - `/ok` reports Redis
  - queue mode returns 404 for `/threads`
- [ ] Implement. Tests pass. Commit.

### Task 7: Deployment and docs
**Files:** Modify `docker-compose.yml`, `README.md`, `.env.example`, `src/agent_server/__main__.py`. Create `deploy/nginx.conf`.

- [ ] Services: postgres, redis, api, queue, nginx. Scale with `--scale`.
- [ ] Rebuild and bring the stack up. `/ok` answers through nginx. Commit.

### Task 8: Multi-replica end-to-end tests
**Files:** Create `tests/e2e/compose.yml` (2 api + 2 queue + nginx on :8100) and `tests/e2e/test_e2e.py` (marker `e2e`).

- [ ] Carry over the 38 checks, plus spec scenarios 1–7. Run them. Commit.

### Task 9: Real-model smoke test and final verification
- [ ] Through the user's stack and the UI proxy: a v2 run with the real model completes. Run the full test suite. Finish the branch.
