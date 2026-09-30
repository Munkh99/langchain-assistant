"""Postgres persistence for assistants, threads and runs.

Checkpoints and the long-term memory store live in the tables managed by
``langgraph-checkpoint-postgres``; this module only owns the resource tables.
"""

from typing import Any
from uuid import UUID

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from . import serde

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
"""

ACTIVE_RUN_STATUSES = ("pending", "running")


def _json(value: Any) -> Jsonb:
    return Jsonb(value, dumps=serde.dumps)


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

    async def search_assistants(self, filters: dict) -> list[dict]:
        where, params = ["TRUE"], []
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

    async def search_threads(self, filters: dict) -> list[dict]:
        where, params = ["TRUE"], []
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

    async def count_threads(self, filters: dict) -> int:
        where, params = ["TRUE"], []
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
    ) -> dict:
        return await self._one(
            """INSERT INTO runs (run_id, thread_id, assistant_id, metadata, kwargs, multitask_strategy)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING *""",
            (run_id, thread_id, assistant_id, _json(metadata), _json(kwargs), multitask_strategy),
        )

    async def get_run(self, thread_id: UUID, run_id: UUID) -> dict | None:
        return await self._one(
            "SELECT * FROM runs WHERE run_id = %s AND thread_id = %s", (run_id, thread_id)
        )

    async def get_run_by_id(self, run_id: UUID) -> dict | None:
        return await self._one("SELECT * FROM runs WHERE run_id = %s", (run_id,))

    async def search_runs(self, filters: dict) -> list[dict]:
        where, params = ["TRUE"], []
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

    async def all_active_runs(self) -> list[dict]:
        return await self._all(
            "SELECT * FROM runs WHERE status = ANY(%s) ORDER BY created_at",
            (list(ACTIVE_RUN_STATUSES),),
        )

    async def set_run_status(self, run_id: UUID, status: str, error: Any = None) -> None:
        await self._one(
            "UPDATE runs SET status = %s, error = %s, updated_at = now() WHERE run_id = %s",
            (status, None if error is None else _json(error), run_id),
        )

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
