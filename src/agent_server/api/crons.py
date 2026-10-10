"""Crons: runs on a schedule, as in langgraph-api (endpoints, and the scheduler on queue workers).

A thread cron runs on its thread; a stateless one gets a new thread per run, deleted
afterwards unless ``on_run_completed`` is ``"keep"``. Runs are created as the cron's
creator, through the same path as a client's run (assistant and thread auth included).
"""

import asyncio
import logging
from datetime import UTC, datetime
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter
from fastapi import APIRouter, Body, HTTPException, Response

from ..auth import AuthUser, current_user, matches, reset_current_user, set_current_user
from .common import _uuid, authorize, check_webhook, get_thread_or_404, page, paginated, resolve_run_assistant, server
from .runs import _create_run

logger = logging.getLogger("agent_server.crons")
router = APIRouter()

CRON_FIELDS = ("cron_id", "assistant_id", "thread_id", "user_id", "end_time", "schedule", "timezone", "payload",
               "next_run_date", "metadata", "on_run_completed", "enabled", "created_at", "updated_at")
# Request fields that describe the cron, not the run it starts.
CRON_ONLY = ("schedule", "end_time", "enabled", "on_run_completed", "timezone")


def cron_out(row: dict) -> dict:
    return {k: row[k] for k in CRON_FIELDS}


def next_run_date(schedule: str, timezone: str | None, now: datetime | None = None) -> datetime:
    base = now or datetime.now(UTC)
    if timezone:
        base = base.astimezone(ZoneInfo(timezone))
    return croniter(schedule, base).get_next(datetime).astimezone(UTC)


def _valid_schedule(schedule) -> str:
    if not isinstance(schedule, str) or not croniter.is_valid(schedule):
        raise HTTPException(
            422,
            f"Invalid cron schedule: {schedule!r}. Use the standard format "
            "(minute hour day_of_month month day_of_week), e.g. '*/5 * * * *'.",
        )
    return schedule


def _valid_timezone(timezone) -> str | None:
    if timezone is None:
        return None
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, KeyError, ValueError, TypeError):
        raise HTTPException(422, f"Invalid timezone: {timezone!r}. Use an IANA name, e.g. 'America/New_York'.") from None
    return timezone


def _end_time(value) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"Invalid end_time: {value!r}") from None


def _with_cron_id(payload: dict, cron_id: UUID) -> dict:
    config = dict(payload.get("config") or {})
    config["configurable"] = {**(config.get("configurable") or {}), "cron_id": str(cron_id)}
    return {**payload, "config": config}


async def _create(body: dict, thread_id: UUID | None) -> dict:
    schedule = _valid_schedule(body.get("schedule"))
    timezone = _valid_timezone(body.get("timezone"))
    await check_webhook(body)
    cron_id = uuid4()
    user = current_user()
    metadata = dict(body.get("metadata") or {})
    value = {
        "payload": body, "schedule": schedule, "cron_id": cron_id, "thread_id": thread_id,
        "user_id": user.identity if user else None, "end_time": body.get("end_time"), "metadata": metadata,
    }
    await authorize("crons", "create", value)  # the handler may add metadata (an owner, say)
    assistant = await resolve_run_assistant(str(body.get("assistant_id") or ""))
    if thread_id is not None:
        await get_thread_or_404(thread_id, "read", {"metadata": metadata})
    payload = _with_cron_id({**body, "assistant_id": str(assistant["assistant_id"])}, cron_id)
    row = await server.db.create_cron({
        "cron_id": cron_id,
        "assistant_id": assistant["assistant_id"],
        "thread_id": thread_id,
        "user_id": user.identity if user else None,
        "auth_user": dict(user) if user else None,
        "schedule": schedule,
        "timezone": timezone,
        "payload": payload,
        "metadata": value["metadata"],
        "next_run_date": next_run_date(schedule, timezone),
        "end_time": _end_time(body.get("end_time")),
        "on_run_completed": None if thread_id is not None else (body.get("on_run_completed") or "delete"),
        "enabled": body.get("enabled", True),
    })
    return cron_out(row)


@router.post("/runs/crons")
async def create_cron(body: dict = Body(...)):
    return await _create(body, None)


@router.post("/threads/{thread_id}/runs/crons")
async def create_thread_cron(thread_id: UUID, body: dict = Body(...)):
    return await _create(body, thread_id)


async def _cron_or_404(cron_id: UUID, action: str, value: dict | None = None) -> dict:
    value = {**(value or {}), "cron_id": cron_id}
    filters = await authorize("crons", action, value)
    row = await server.db.get_cron(cron_id)
    if row is None or not matches(row["metadata"], filters):
        raise HTTPException(404, f"Cron '{cron_id}' not found")
    return row


@router.post("/runs/crons/search")
async def search_crons(body: dict = Body(default_factory=dict)):
    filters = await authorize("crons", "search", body)
    for key in ("assistant_id", "thread_id"):
        if body.get(key):
            body = {**body, key: _uuid(str(body[key]), key)}
    offset, limit = page(body)
    rows = await server.db.search_crons({**body, "limit": limit + 1}, filters)
    return paginated(rows, offset, limit, cron_out, body.get("select"))


@router.post("/runs/crons/count")
async def count_crons(body: dict = Body(default_factory=dict)):
    filters = await authorize("crons", "search", body)
    return await server.db.count_crons(body, filters)


@router.get("/runs/crons/{cron_id}")
async def get_cron(cron_id: UUID):
    return cron_out(await _cron_or_404(cron_id, "read"))


@router.patch("/runs/crons/{cron_id}")
async def patch_cron(cron_id: UUID, body: dict = Body(default_factory=dict)):
    if not body:
        raise HTTPException(400, "Request body cannot be empty")
    await check_webhook(body)
    run_fields = {k: v for k, v in body.items() if k not in (*CRON_ONLY, "metadata")}
    value = {k: body.get(k) for k in ("schedule", "end_time", "enabled", "on_run_completed")}
    value.update(payload=run_fields or None, metadata=body.get("metadata"))
    cron = await _cron_or_404(cron_id, "update", value)
    fields: dict = {}
    timezone = _valid_timezone(body["timezone"]) if "timezone" in body else cron["timezone"]
    if "timezone" in body:
        fields["timezone"] = timezone
    if body.get("schedule") is not None:
        fields["schedule"] = _valid_schedule(body["schedule"])
    if "schedule" in fields or "timezone" in fields:
        fields["next_run_date"] = next_run_date(fields.get("schedule", cron["schedule"]), timezone)
    if "end_time" in body:  # an explicit null clears it
        fields["end_time"] = _end_time(body["end_time"])
    for key in ("enabled", "on_run_completed"):
        if body.get(key) is not None:
            fields[key] = body[key]
    if body.get("metadata") is not None:
        fields["metadata"] = {**cron["metadata"], **body["metadata"]}
    if run_fields:  # shallow merge, keeping the assistant and the cron id
        merged = {**cron["payload"], **run_fields, "assistant_id": cron["payload"].get("assistant_id")}
        fields["payload"] = _with_cron_id(merged, cron_id)
    if not fields:
        raise HTTPException(400, "No fields to update")
    return cron_out(await server.db.update_cron(cron_id, fields))


@router.delete("/runs/crons/{cron_id}", status_code=204)
async def delete_cron(cron_id: UUID):
    await _cron_or_404(cron_id, "delete")
    await server.db.delete_cron(cron_id)
    return Response(status_code=204)


# -- scheduler (queue workers) ------------------------------------------------


class CronScheduler:
    """Every ``interval`` seconds, starts a run for each due cron (CRON_SCHEDULER_SLEEP_TIME)."""

    def __init__(self, interval: float = 5, batch_size: int = 100):
        self.interval = interval
        self.batch_size = batch_size
        self._task: asyncio.Task | None = None

    async def tick(self) -> int:
        """Start the runs of every cron that is due now; returns how many were started."""
        started = 0
        while True:
            due = await server.db.claim_due_crons(self.batch_size, next_run_date)
            for cron in due:
                started += await self._start(cron)
            if len(due) < self.batch_size:
                return started

    async def _start(self, cron: dict) -> int:
        payload = {k: v for k, v in cron["payload"].items() if k not in CRON_ONLY}
        payload["metadata"] = {**cron["metadata"], **(payload.get("metadata") or {})}
        if cron["on_run_completed"] == "keep":
            payload.setdefault("on_completion", "keep")
        token = set_current_user(AuthUser(cron["auth_user"]) if cron["auth_user"] else None)
        try:
            await _create_run(cron["thread_id"], payload)
            return 1
        except Exception:  # noqa: BLE001 - one bad cron must not stop the others
            logger.exception("Could not start the run of cron %s", cron["cron_id"])
            return 0
        finally:
            reset_current_user(token)

    async def _run_forever(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:  # noqa: BLE001 - next tick retries
                logger.exception("Cron scheduler tick failed")
            await asyncio.sleep(self.interval)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run_forever(), name="cron-scheduler")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
