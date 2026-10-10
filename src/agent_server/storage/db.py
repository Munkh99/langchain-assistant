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

-- Thread TTL (langgraph.json checkpointer.ttl, or per thread): the sweeper deletes expired threads.
ALTER TABLE threads ADD COLUMN IF NOT EXISTS expires_at timestamptz;
-- When the thread's state last changed (a run finished, state was updated).
ALTER TABLE threads ADD COLUMN IF NOT EXISTS state_updated_at timestamptz DEFAULT now();
CREATE INDEX IF NOT EXISTS threads_expires_idx ON threads (expires_at) WHERE expires_at IS NOT NULL;

-- Every version of an assistant; the assistants row holds the one in use.
CREATE TABLE IF NOT EXISTS assistant_versions (
    assistant_id uuid NOT NULL REFERENCES assistants (assistant_id) ON DELETE CASCADE,
    version integer NOT NULL,
    graph_id text NOT NULL,
    config jsonb NOT NULL DEFAULT '{}',
    context jsonb NOT NULL DEFAULT '{}',
    metadata jsonb NOT NULL DEFAULT '{}',
    name text,
    description text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (assistant_id, version)
);
-- Scheduled runs. thread_id NULL: each run gets a new thread (on_run_completed: delete | keep).
CREATE TABLE IF NOT EXISTS crons (
    cron_id uuid PRIMARY KEY,
    assistant_id uuid NOT NULL REFERENCES assistants (assistant_id) ON DELETE CASCADE,
    thread_id uuid REFERENCES threads (thread_id) ON DELETE CASCADE,
    user_id text,
    auth_user jsonb,  -- the creator, whom the cron's runs run as
    schedule text NOT NULL,
    timezone text,
    payload jsonb NOT NULL DEFAULT '{}',
    metadata jsonb NOT NULL DEFAULT '{}',
    next_run_date timestamptz,
    end_time timestamptz,
    on_run_completed text,
    enabled boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS crons_due_idx ON crons (next_run_date) WHERE enabled;

-- Assistants from before versions were kept start with their current one.
INSERT INTO assistant_versions (assistant_id, version, graph_id, config, context, metadata, name, description, created_at)
SELECT assistant_id, version, graph_id, config, context, metadata, name, description, updated_at FROM assistants
ON CONFLICT DO NOTHING;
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
      AND r.created_at <= now()  -- after_seconds puts created_at in the future
      AND r.created_at = (SELECT min(p.created_at) FROM runs p
                          WHERE p.thread_id = r.thread_id AND p.status = 'pending')
      AND NOT EXISTS (SELECT 1 FROM runs x WHERE x.thread_id = r.thread_id AND x.status = 'running')
    ORDER BY r.created_at
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING *
"""

# Renews a worker's leases; also run from the worker's lease thread on its own connection.
RENEW_LEASES = """
UPDATE runs SET lease_until = now() + make_interval(secs => %s)
WHERE worker_id = %s AND status = 'running' AND run_id = ANY(%s)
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
        self.uri = uri
        # Minutes until a new thread expires, unless its request sets a TTL (None: never).
        self.default_thread_ttl_minutes: float | None = None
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

    @staticmethod
    async def _record_version(conn, assistant_id: UUID) -> None:
        """Keep the assistant's current version in assistant_versions (no-op if it's there)."""
        await conn.execute(
            """INSERT INTO assistant_versions (assistant_id, version, graph_id, config, context, metadata, name, description)
               SELECT assistant_id, version, graph_id, config, context, metadata, name, description
               FROM assistants WHERE assistant_id = %s
               ON CONFLICT DO NOTHING""",
            (assistant_id,),
        )

    async def upsert_system_assistant(self, assistant_id: UUID, graph_id: str) -> None:
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """INSERT INTO assistants (assistant_id, graph_id, name, metadata)
                   VALUES (%s, %s, %s, %s) ON CONFLICT (assistant_id) DO NOTHING""",
                (assistant_id, graph_id, graph_id, _json({"created_by": "system"})),
            )
            await self._record_version(conn, assistant_id)

    async def create_assistant(self, assistant_id: UUID, data: dict, if_exists: str) -> dict | None:
        conflict = "DO NOTHING" if if_exists == "do_nothing" else ""
        query = f"""INSERT INTO assistants
                (assistant_id, graph_id, name, description, config, context, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                {"ON CONFLICT (assistant_id) " + conflict if conflict else ""}
                RETURNING *"""
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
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
            row = await cur.fetchone()
            if row is not None:  # created now, not found by if_exists=do_nothing
                await self._record_version(conn, assistant_id)
        return row or await self.get_assistant(assistant_id)

    async def get_assistant(self, assistant_id: UUID) -> dict | None:
        return await self._one("SELECT * FROM assistants WHERE assistant_id = %s", (assistant_id,))

    async def update_assistant(self, assistant_id: UUID, data: dict) -> dict | None:
        """Save the change as a new version (one past the highest, even after set_latest)."""
        sets, params = [
            "version = coalesce((SELECT max(v.version) FROM assistant_versions v"
            " WHERE v.assistant_id = assistants.assistant_id), version) + 1",
            "updated_at = now()",
        ], []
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
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                f"UPDATE assistants SET {', '.join(sets)} WHERE assistant_id = %s RETURNING *",
                (*params, assistant_id),
            )
            row = await cur.fetchone()
            if row is not None:
                await self._record_version(conn, assistant_id)
        return row

    async def assistant_versions(self, assistant_id: UUID, metadata: dict | None, limit: int, offset: int) -> list[dict]:
        where, params = ["assistant_id = %s"], [assistant_id]
        if metadata:
            where.append("metadata @> %s")
            params.append(_json(metadata))
        return await self._all(
            f"""SELECT assistant_id, version, graph_id, config, context, metadata, created_at, name, description
                FROM assistant_versions WHERE {' AND '.join(where)} ORDER BY version DESC LIMIT %s OFFSET %s""",
            (*params, limit, offset),
        )

    async def set_latest_assistant_version(self, assistant_id: UUID, version: int) -> dict | None:
        """Switch the assistant to one of its versions; None if there is no such version."""
        return await self._one(
            """UPDATE assistants a SET config = v.config, metadata = v.metadata, version = v.version,
                      name = v.name, description = v.description, updated_at = now()
               FROM assistant_versions v
               WHERE a.assistant_id = %s AND v.assistant_id = a.assistant_id AND v.version = %s
               RETURNING a.*""",
            (assistant_id, version),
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

    async def create_thread(
        self, thread_id: UUID, metadata: dict, if_exists: str, ttl_minutes: float | None = None
    ) -> dict | None:
        """Returns None when the thread exists and if_exists is 'raise'."""
        ttl_minutes = ttl_minutes if ttl_minutes is not None else self.default_thread_ttl_minutes
        row = await self._one(
            """INSERT INTO threads (thread_id, metadata, expires_at)
               VALUES (%s, %s, now() + %s * interval '1 minute')
               ON CONFLICT (thread_id) DO NOTHING RETURNING *""",
            (thread_id, _json(metadata), ttl_minutes),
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
            elif key == "ttl_minutes":  # the 'delete' window restarts when a TTL is set
                sets.append("expires_at = now() + %s * interval '1 minute'")
                params.append(value)
            elif key == "state_values":
                sets += ["state_values = %s", "state_updated_at = now()"]
                params.append(None if value is None else _json(value))
            elif key in ("metadata", "config", "interrupts", "error"):
                sets.append(f"{key} = %s")
                params.append(None if value is None else _json(value))
            else:
                sets.append(f"{key} = %s")
                params.append(value)
        return await self._one(
            f"UPDATE threads SET {', '.join(sets)} WHERE thread_id = %s RETURNING *",
            (*params, thread_id),
        )

    # -- crons --------------------------------------------------------------

    async def create_cron(self, cron: dict) -> dict:
        columns = ("cron_id", "assistant_id", "thread_id", "user_id", "auth_user", "schedule", "timezone", "payload",
                   "metadata", "next_run_date", "end_time", "on_run_completed", "enabled")
        values = [_json(cron[c]) if c in ("payload", "metadata", "auth_user") and cron[c] is not None else cron[c]
                  for c in columns]
        return await self._one(
            f"INSERT INTO crons ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))}) RETURNING *",
            tuple(values),
        )

    async def get_cron(self, cron_id: UUID) -> dict | None:
        return await self._one("SELECT * FROM crons WHERE cron_id = %s", (cron_id,))

    async def update_cron(self, cron_id: UUID, fields: dict) -> dict | None:
        sets, params = ["updated_at = now()"], []
        for key, value in fields.items():
            sets.append(f"{key} = %s")
            params.append(_json(value) if key in ("payload", "metadata") else value)
        return await self._one(
            f"UPDATE crons SET {', '.join(sets)} WHERE cron_id = %s RETURNING *", (*params, cron_id)
        )

    async def delete_cron(self, cron_id: UUID) -> bool:
        return await self._one("DELETE FROM crons WHERE cron_id = %s RETURNING cron_id", (cron_id,)) is not None

    def _cron_where(self, filters: dict, auth_filters: dict | None) -> tuple[list[str], list]:
        where, params = _auth_where(auth_filters)
        for key in ("assistant_id", "thread_id"):
            if filters.get(key):
                where.append(f"{key} = %s")
                params.append(filters[key])
        if filters.get("enabled") is not None:
            where.append("enabled = %s")
            params.append(filters["enabled"])
        if filters.get("metadata"):
            where.append("metadata @> %s")
            params.append(_json(filters["metadata"]))
        return where, params

    async def search_crons(self, filters: dict, auth_filters: dict | None = None) -> list[dict]:
        where, params = self._cron_where(filters, auth_filters)
        order = _order(
            filters.get("sort_by"),
            filters.get("sort_order"),
            {"cron_id", "assistant_id", "thread_id", "next_run_date", "end_time", "created_at", "updated_at"},
            "created_at",
        )
        return await self._all(
            f"SELECT * FROM crons WHERE {' AND '.join(where)} ORDER BY {order} LIMIT %s OFFSET %s",
            (*params, int(filters.get("limit") or 10), int(filters.get("offset") or 0)),
        )

    async def count_crons(self, filters: dict, auth_filters: dict | None = None) -> int:
        where, params = self._cron_where(filters, auth_filters)
        row = await self._one(f"SELECT count(*) AS n FROM crons WHERE {' AND '.join(where)}", tuple(params))
        return row["n"]

    async def claim_due_crons(self, limit: int, next_run_date) -> list[dict]:
        """Due crons, each moved to its next run date in the same transaction, so of several
        schedulers exactly one fires it. ``next_run_date(schedule, timezone)`` computes the date."""
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """SELECT * FROM crons
                   WHERE enabled AND next_run_date <= now() AND (end_time IS NULL OR end_time > now())
                   ORDER BY next_run_date LIMIT %s FOR UPDATE SKIP LOCKED""",
                (limit,),
            )
            rows = await cur.fetchall()
            for row in rows:
                await conn.execute(
                    "UPDATE crons SET next_run_date = %s WHERE cron_id = %s",
                    (next_run_date(row["schedule"], row["timezone"]), row["cron_id"]),
                )
        return rows

    async def queue_stats(self) -> dict:
        """Pending/running counts and pending wait times (seconds), for /metrics."""
        return await self._one(
            """WITH pending AS (
                   SELECT greatest(extract(epoch FROM now() - r.created_at), 0)::float AS wait,
                          NOT EXISTS (SELECT 1 FROM runs x WHERE x.thread_id = r.thread_id AND x.status = 'running')
                          AND r.created_at = (SELECT min(p.created_at) FROM runs p
                                              WHERE p.thread_id = r.thread_id AND p.status = 'pending') AS unblocked
                   FROM runs r WHERE r.status = 'pending'
               )
               SELECT (SELECT count(*) FROM pending) AS pending,
                      (SELECT count(*) FROM runs WHERE status = 'running') AS running,
                      coalesce((SELECT max(wait) FROM pending), 0) AS wait_max,
                      coalesce((SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY wait) FROM pending), 0) AS wait_med,
                      coalesce((SELECT max(wait) FROM pending WHERE unblocked), 0) AS unblocked_wait_max"""
        )

    async def copy_thread(self, source_id: UUID, new_id: UUID) -> dict | None:
        """A new idle thread with the source's metadata and cached state (checkpoints: copy_checkpoints)."""
        return await self._one(
            """INSERT INTO threads (thread_id, metadata, status, state_values, interrupts, expires_at)
               SELECT %s, metadata, 'idle', state_values, interrupts, now() + %s * interval '1 minute'
               FROM threads WHERE thread_id = %s RETURNING *""",
            (new_id, self.default_thread_ttl_minutes, source_id),
        )

    async def copy_checkpoints(self, source_id: UUID, target_id: UUID) -> None:
        """Copy every checkpoint, blob and pending write of a thread (the full history, so
        DeltaChannel state still rebuilds). For checkpointers without ``acopy_thread``."""
        async with self.pool.connection() as conn, conn.transaction():
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                cur = await conn.execute(
                    "SELECT column_name FROM information_schema.columns"
                    " WHERE table_schema = current_schema() AND table_name = %s ORDER BY ordinal_position",
                    (table,),
                )
                columns = [row["column_name"] for row in await cur.fetchall()]
                if not columns:
                    continue
                values = ", ".join("%s" if c == "thread_id" else c for c in columns)
                await conn.execute(
                    f"INSERT INTO {table} ({', '.join(columns)}) SELECT {values} FROM {table} WHERE thread_id = %s",
                    (str(target_id), str(source_id)),
                )

    async def runs_with_status(self, statuses: list[str], auth_filters: dict | None = None) -> list[dict]:
        """Runs in these statuses, on threads the caller may update."""
        from ..auth import filter_sql

        where, params = filter_sql(auth_filters, column="t.metadata")
        return await self._all(
            f"""SELECT r.* FROM runs r JOIN threads t ON t.thread_id = r.thread_id
                WHERE r.status = ANY(%s) {''.join(' AND ' + w for w in where)}""",
            (statuses, *params),
        )

    async def delete_expired_threads(self, limit: int) -> list[UUID]:
        """Delete up to ``limit`` expired threads (with their runs) that have no run in flight."""
        rows = await self._all(
            """DELETE FROM threads WHERE thread_id IN (
                   SELECT t.thread_id FROM threads t
                   WHERE t.expires_at < now()
                     AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.thread_id = t.thread_id
                                     AND r.status IN ('pending', 'running'))
                   ORDER BY t.expires_at LIMIT %s
                   FOR UPDATE SKIP LOCKED
               ) RETURNING thread_id""",
            (limit,),
        )
        return [row["thread_id"] for row in rows]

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
            {"thread_id", "status", "created_at", "updated_at", "state_updated_at"},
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
        after_seconds: float = 0,
    ) -> dict:
        """Insert a pending run and mark its thread busy, atomically.

        With ``after_seconds``, the run is created that far in the future (as langgraph-api
        does); workers don't claim it before then.
        """
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """INSERT INTO runs (run_id, thread_id, assistant_id, metadata, kwargs, multitask_strategy, created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, now() + %s * interval '1 second') RETURNING *""",
                (run_id, thread_id, assistant_id, _json(metadata), _json(kwargs), multitask_strategy, after_seconds),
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
        await self._one(RENEW_LEASES, (lease_seconds, worker_id, list(run_ids)))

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

    async def finish_run(
        self, run_id: UUID, worker_id: str, status: str, error: Any, thread: dict | None = None
    ) -> bool:
        """Record a run's outcome, only if this worker still holds it.

        With ``thread`` (status, state_values, interrupts, error), the thread row is updated in
        the same transaction; it stays 'busy' while another run on it is pending or running.
        """
        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """UPDATE runs SET status = %s, error = %s, worker_id = NULL, lease_until = NULL, updated_at = now()
                   WHERE run_id = %s AND worker_id = %s AND status = 'running' RETURNING thread_id""",
                (status, None if error is None else _json(error), run_id, worker_id),
            )
            row = await cur.fetchone()
            if row is None:
                return False
            if thread is not None:
                sets, params = ["updated_at = now()"], []
                if "state_values" in thread:
                    sets += ["state_values = %s", "state_updated_at = now()"]
                    params.append(None if thread["state_values"] is None else _json(thread["state_values"]))
                for key in ("interrupts", "error"):
                    if key in thread:
                        sets.append(f"{key} = %s")
                        params.append(None if thread[key] is None else _json(thread[key]))
                sets.append(
                    "status = CASE WHEN EXISTS (SELECT 1 FROM runs WHERE thread_id = %s"
                    " AND status IN ('pending', 'running')) THEN 'busy' ELSE %s END"
                )
                params += [row["thread_id"], thread["status"]]
                await conn.execute(
                    f"UPDATE threads SET {', '.join(sets)} WHERE thread_id = %s", (*params, row["thread_id"])
                )
        return True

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
