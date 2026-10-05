"""Postgres persistence for assistants, threads and runs.

Checkpoints and the long-term memory store live in the tables managed by
``langgraph-checkpoint-postgres``; this module only owns the resource tables.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import psycopg.errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from ..wire import serde

SCHEMA = """
CREATE TABLE IF NOT EXISTS assistants (
    assistant_id uuid PRIMARY KEY,
    graph_id text NOT NULL,
    name text NOT NULL,
    description text,
    config jsonb NOT NULL DEFAULT '{}',
    context jsonb NOT NULL DEFAULT '{}',
    metadata jsonb NOT NULL DEFAULT '{}',
    version integer NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS threads (
    thread_id uuid PRIMARY KEY,
    metadata jsonb NOT NULL DEFAULT '{}',
    config jsonb NOT NULL DEFAULT '{}',
    status text NOT NULL DEFAULT 'idle',
    state_values jsonb,
    interrupts jsonb NOT NULL DEFAULT '{}',
    error jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS threads_metadata_idx ON threads USING gin (metadata jsonb_path_ops);
CREATE INDEX IF NOT EXISTS threads_updated_at_idx ON threads (updated_at DESC);

CREATE TABLE IF NOT EXISTS runs (
    run_id uuid PRIMARY KEY,
    thread_id uuid NOT NULL REFERENCES threads (thread_id) ON DELETE CASCADE,
    assistant_id uuid NOT NULL,
    status text NOT NULL DEFAULT 'pending',
    metadata jsonb NOT NULL DEFAULT '{}',
    kwargs jsonb NOT NULL DEFAULT '{}',
    multitask_strategy text NOT NULL DEFAULT 'enqueue',
    error jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS runs_thread_idx ON runs (thread_id, created_at DESC);
CREATE INDEX IF NOT EXISTS runs_status_idx ON runs (status) WHERE status IN ('pending', 'running');

-- Queue: which worker holds a running run, until when, and how often it was claimed.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS worker_id text;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS lease_until timestamptz;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS attempt integer NOT NULL DEFAULT 0;
-- At most one running run per thread, across every worker.
CREATE UNIQUE INDEX IF NOT EXISTS runs_one_running_per_thread ON runs (thread_id) WHERE status = 'running';
"""

# Serializes schema setup when several replicas start at once.
SETUP_LOCK_ID = 7_263_541

CLAIM_RUN = """
UPDATE runs SET status = 'running', worker_id = %(worker_id)s,
       lease_until = now() + make_interval(secs => %(lease)s),
       attempt = attempt + 1, updated_at = now()
WHERE run_id = (
    SELECT r.run_id FROM runs r
    WHERE r.status = 'pending'
      AND r.created_at = (SELECT min(p.created_at) FROM runs p
                          WHERE p.thread_id = r.thread_id AND p.status = 'pending')
      AND NOT EXISTS (SELECT 1 FROM runs x WHERE x.thread_id = r.thread_id AND x.status = 'running')
    ORDER BY r.created_at
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING *
"""

# A NULL lease means the row predates leases (or was never renewed): treat it as expired.
EXPIRED = "status = 'running' AND (lease_until IS NULL OR lease_until < now())"

ACTIVE_RUN_STATUSES = ("pending", "running")


def _json(value: Any) -> Jsonb:
    return Jsonb(value, dumps=serde.dumps)


def _auth_where(auth_filters: dict | None) -> tuple[list[str], list[Any]]:
    from ..auth import filter_sql

    where, params = filter_sql(auth_filters)
    return ["TRUE", *where], params


def _order(sort_by: str | None, sort_order: str | None, allowed: set[str], default: str) -> str:
    column = sort_by if sort_by in allowed else default
    direction = "ASC" if (sort_order or "").lower() == "asc" else "DESC"
    return f"{column} {direction}"


class Database:
    def __init__(self, uri: str, max_size: int):
        self.pool = AsyncConnectionPool(
            uri,
            min_size=1,
            max_size=max_size,
            open=False,
            # Required by langgraph-checkpoint-postgres, which shares this pool.
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )

    async def open(self) -> None:
        await self.pool.open(wait=True)

    @asynccontextmanager
    async def setup_lock(self) -> AsyncIterator[None]:
        """Hold a cluster-wide advisory lock while running migrations."""
        async with self.pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_lock(%s)", (SETUP_LOCK_ID,))
            try:
                yield
            finally:
                await conn.execute("SELECT pg_advisory_unlock(%s)", (SETUP_LOCK_ID,))

    async def migrate(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(SCHEMA, prepare=False)

    async def close(self) -> None:
        await self.pool.close()

    async def _one(self, query: str, params: tuple | dict = ()) -> dict | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(query, params)
            return await cur.fetchone() if cur.description else None

    async def _all(self, query: str, params: tuple | dict = ()) -> list[dict]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(query, params)
            return await cur.fetchall()

    # -- assistants ---------------------------------------------------------

    async def upsert_system_assistant(self, assistant_id: UUID, graph_id: str) -> None:
        await self._one(
            """INSERT INTO assistants (assistant_id, graph_id, name, metadata)
               VALUES (%s, %s, %s, %s) ON CONFLICT (assistant_id) DO NOTHING""",
            (assistant_id, graph_id, graph_id, _json({"created_by": "system"})),
        )

    async def create_assistant(self, assistant_id: UUID, data: dict, if_exists: str) -> dict | None:
        conflict = "DO NOTHING" if if_exists == "do_nothing" else ""
        query = f"""INSERT INTO assistants
                (assistant_id, graph_id, name, description, config, context, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                {"ON CONFLICT (assistant_id) " + conflict if conflict else ""}
                RETURNING *"""
        row = await self._one(
            query,
            (
                assistant_id,
                data["graph_id"],
                data.get("name") or data["graph_id"],
                data.get("description"),
                _json(data.get("config") or {}),
                _json(data.get("context") or {}),
                _json(data.get("metadata") or {}),
            ),
        )
        return row or await self.get_assistant(assistant_id)

    async def get_assistant(self, assistant_id: UUID) -> dict | None:
        return await self._one("SELECT * FROM assistants WHERE assistant_id = %s", (assistant_id,))

    async def update_assistant(self, assistant_id: UUID, data: dict) -> dict | None:
        sets, params = ["version = version + 1", "updated_at = now()"], []
        for key in ("graph_id", "name", "description"):
            if data.get(key) is not None:
                sets.append(f"{key} = %s")
                params.append(data[key])
        for key in ("config", "context"):
            if data.get(key) is not None:
                sets.append(f"{key} = %s")
                params.append(_json(data[key]))
        if data.get("metadata") is not None:
            sets.append("metadata = metadata || %s")
            params.append(_json(data["metadata"]))
        return await self._one(
            f"UPDATE assistants SET {', '.join(sets)} WHERE assistant_id = %s RETURNING *",
            (*params, assistant_id),
        )

    async def delete_assistant(self, assistant_id: UUID) -> bool:
        row = await self._one(
            "DELETE FROM assistants WHERE assistant_id = %s RETURNING assistant_id", (assistant_id,)
        )
        return row is not None

    async def search_assistants(self, filters: dict, auth_filters: dict | None = None) -> list[dict]:
        where, params = _auth_where(auth_filters)
        if filters.get("graph_id"):
            where.append("graph_id = %s")
            params.append(filters["graph_id"])
        if filters.get("name"):
            where.append("name ILIKE %s")
            params.append(f"%{filters['name']}%")
        if filters.get("metadata"):
            where.append("metadata @> %s")
            params.append(_json(filters["metadata"]))
        order = _order(
            filters.get("sort_by"),
            filters.get("sort_order"),
            {"assistant_id", "graph_id", "name", "created_at", "updated_at"},
            "created_at",
        )
        return await self._all(
            f"SELECT * FROM assistants WHERE {' AND '.join(where)} ORDER BY {order} LIMIT %s OFFSET %s",
            (*params, int(filters.get("limit") or 10), int(filters.get("offset") or 0)),
        )

    # -- threads ------------------------------------------------------------

    async def create_thread(self, thread_id: UUID, metadata: dict, if_exists: str) -> dict | None:
        """Returns None when the thread exists and if_exists is 'raise'."""
        row = await self._one(
            """INSERT INTO threads (thread_id, metadata) VALUES (%s, %s)
               ON CONFLICT (thread_id) DO NOTHING RETURNING *""",
            (thread_id, _json(metadata)),
        )
        if row is not None:
            return row
        return None if if_exists != "do_nothing" else await self.get_thread(thread_id)

    async def get_thread(self, thread_id: UUID) -> dict | None:
        return await self._one("SELECT * FROM threads WHERE thread_id = %s", (thread_id,))

    async def update_thread(self, thread_id: UUID, **fields: Any) -> dict | None:
        sets, params = ["updated_at = now()"], []
        for key, value in fields.items():
            if key == "metadata_patch":
                sets.append("metadata = metadata || %s")
                params.append(_json(value))
            elif key in ("metadata", "config", "state_values", "interrupts", "error"):
                sets.append(f"{key} = %s")
                params.append(None if value is None else _json(value))
            else:
                sets.append(f"{key} = %s")
                params.append(value)
        return await self._one(
            f"UPDATE threads SET {', '.join(sets)} WHERE thread_id = %s RETURNING *",
            (*params, thread_id),
        )

    async def delete_thread(self, thread_id: UUID) -> bool:
        row = await self._one(
            "DELETE FROM threads WHERE thread_id = %s RETURNING thread_id", (thread_id,)
        )
        return row is not None

    async def search_threads(self, filters: dict, auth_filters: dict | None = None) -> list[dict]:
        where, params = _auth_where(auth_filters)
        if filters.get("ids"):
            where.append("thread_id = ANY(%s::uuid[])")
            params.append(filters["ids"])
        if filters.get("status"):
            where.append("status = %s")
            params.append(filters["status"])
        if filters.get("metadata"):
            where.append("metadata @> %s")
            params.append(_json(filters["metadata"]))
        if filters.get("values"):
            where.append("state_values @> %s")
            params.append(_json(filters["values"]))
        order = _order(
            filters.get("sort_by"),
            filters.get("sort_order"),
            {"thread_id", "status", "created_at", "updated_at"},
            "created_at",
        )
        return await self._all(
            f"SELECT * FROM threads WHERE {' AND '.join(where)} ORDER BY {order} LIMIT %s OFFSET %s",
            (*params, int(filters.get("limit") or 10), int(filters.get("offset") or 0)),
        )

    async def count_threads(self, filters: dict, auth_filters: dict | None = None) -> int:
        where, params = _auth_where(auth_filters)
        if filters.get("status"):
            where.append("status = %s")
            params.append(filters["status"])
        if filters.get("metadata"):
            where.append("metadata @> %s")
            params.append(_json(filters["metadata"]))
        row = await self._one(f"SELECT count(*) AS n FROM threads WHERE {' AND '.join(where)}", tuple(params))
        return row["n"] if row else 0

    # -- runs ---------------------------------------------------------------

    async def create_run(
        self,
        run_id: UUID,
        thread_id: UUID,
        assistant_id: UUID,
        metadata: dict,
        kwargs: dict,
        multitask_strategy: str,
        *,
        graph_id: str,
    ) -> dict:
        """Insert a pending run and mark its thread busy, atomically."""
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """INSERT INTO runs (run_id, thread_id, assistant_id, metadata, kwargs, multitask_strategy)
                   VALUES (%s, %s, %s, %s, %s, %s) RETURNING *""",
                (run_id, thread_id, assistant_id, _json(metadata), _json(kwargs), multitask_strategy),
            )
            run = await cur.fetchone()
            await conn.execute(
                """UPDATE threads SET status = 'busy', metadata = metadata || %s, updated_at = now()
                   WHERE thread_id = %s""",
                (_json({"graph_id": graph_id, "assistant_id": str(assistant_id)}), thread_id),
            )
        return run

    async def get_run(self, thread_id: UUID, run_id: UUID) -> dict | None:
        return await self._one(
            "SELECT * FROM runs WHERE run_id = %s AND thread_id = %s", (run_id, thread_id)
        )

    async def get_run_by_id(self, run_id: UUID) -> dict | None:
        return await self._one("SELECT * FROM runs WHERE run_id = %s", (run_id,))

    async def search_runs(self, filters: dict, auth_filters: dict | None = None) -> list[dict]:
        """Runs are visible when their thread is (runs inherit the thread's access)."""
        thread_where, params = _auth_where(auth_filters)
        where = [f"thread_id IN (SELECT thread_id FROM threads WHERE {' AND '.join(thread_where)})"]
        for key in ("thread_id", "assistant_id", "status"):
            if filters.get(key):
                where.append(f"{key} = %s")
                params.append(filters[key])
        if filters.get("metadata"):
            where.append("metadata @> %s")
            params.append(_json(filters["metadata"]))
        return await self._all(
            f"SELECT * FROM runs WHERE {' AND '.join(where)} ORDER BY created_at DESC LIMIT %s OFFSET %s",
            (*params, int(filters.get("limit") or 10), int(filters.get("offset") or 0)),
        )

    async def list_runs(self, thread_id: UUID, limit: int, offset: int, status: str | None) -> list[dict]:
        where, params = ["thread_id = %s"], [thread_id]
        if status:
            where.append("status = %s")
            params.append(status)
        return await self._all(
            f"SELECT * FROM runs WHERE {' AND '.join(where)} ORDER BY created_at DESC LIMIT %s OFFSET %s",
            (*params, limit, offset),
        )

    async def active_runs(self, thread_id: UUID) -> list[dict]:
        return await self._all(
            "SELECT * FROM runs WHERE thread_id = %s AND status = ANY(%s) ORDER BY created_at",
            (thread_id, list(ACTIVE_RUN_STATUSES)),
        )

    # -- queue ----------------------------------------------------------------

    async def claim_run(self, worker_id: str, lease_seconds: float) -> dict | None:
        """Atomically take the next runnable run: oldest first, one per thread."""
        for _ in range(3):
            try:
                return await self._one(CLAIM_RUN, {"worker_id": worker_id, "lease": lease_seconds})
            except psycopg.errors.UniqueViolation:
                continue  # another worker won a race for the same thread
        return None

    async def heartbeat(self, worker_id: str, lease_seconds: float, run_ids: list[UUID]) -> None:
        """Extend the lease on the runs this worker is executing."""
        await self._one(
            """UPDATE runs SET lease_until = now() + make_interval(secs => %s)
               WHERE worker_id = %s AND status = 'running' AND run_id = ANY(%s)""",
            (lease_seconds, worker_id, list(run_ids)),
        )

    async def reap_expired(self) -> list[dict]:
        """Put runs whose worker stopped renewing its lease back in the queue."""
        return await self._all(
            f"""UPDATE runs SET status = 'pending', worker_id = NULL, lease_until = NULL, updated_at = now()
                WHERE {EXPIRED} RETURNING *"""
        )

    async def fail_expired(self, error: dict) -> list[dict]:
        return await self._all(
            f"""UPDATE runs SET status = 'error', error = %s, worker_id = NULL, lease_until = NULL,
                       updated_at = now()
                WHERE {EXPIRED} RETURNING *""",
            (_json(error),),
        )

    async def release_runs(self, worker_id: str, run_ids: list[UUID]) -> None:
        """Hand runs back to the queue (graceful shutdown)."""
        await self._one(
            """UPDATE runs SET status = 'pending', worker_id = NULL, lease_until = NULL, updated_at = now()
               WHERE run_id = ANY(%s) AND worker_id = %s AND status = 'running'""",
            (list(run_ids), worker_id),
        )

    async def finish_run(self, run_id: UUID, worker_id: str, status: str, error: Any) -> bool:
        """Record a run's outcome, only if this worker still holds it."""
        row = await self._one(
            """UPDATE runs SET status = %s, error = %s, worker_id = NULL, lease_until = NULL, updated_at = now()
               WHERE run_id = %s AND worker_id = %s AND status = 'running' RETURNING run_id""",
            (status, None if error is None else _json(error), run_id, worker_id),
        )
        return row is not None

    async def cancel_pending(self, run_id: UUID) -> dict | None:
        return await self._one(
            """UPDATE runs SET status = 'interrupted', updated_at = now()
               WHERE run_id = %s AND status = 'pending' RETURNING *""",
            (run_id,),
        )

    async def delete_pending(self, run_id: UUID) -> dict | None:
        return await self._one("DELETE FROM runs WHERE run_id = %s AND status = 'pending' RETURNING *", (run_id,))

    async def delete_run(self, thread_id: UUID, run_id: UUID) -> bool:
        row = await self._one(
            "DELETE FROM runs WHERE run_id = %s AND thread_id = %s RETURNING run_id", (run_id, thread_id)
        )
        return row is not None

    async def delete_run_checkpoints(self, thread_id: UUID, run_id: UUID) -> None:
        """Remove checkpoints written by a run (used by the 'rollback' strategy)."""
        async with self.pool.connection() as conn:
            await conn.execute(
                "DELETE FROM checkpoint_writes WHERE thread_id = %s AND checkpoint_id IN "
                "(SELECT checkpoint_id FROM checkpoints WHERE thread_id = %s AND metadata->>'run_id' = %s)",
                (str(thread_id), str(thread_id), str(run_id)),
            )
            await conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = %s AND metadata->>'run_id' = %s",
                (str(thread_id), str(run_id)),
            )
