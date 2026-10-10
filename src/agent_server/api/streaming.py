"""Event streaming protocol (v2), used by `useStream` in @langchain/react >= 1.0."""

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from ..wire.protocol import Filter, is_supported_channel
from ..auth import matches
from .common import JSON, authorize, authorize_run, resolve_run_assistant, server, sse
from .run_service import RunConflict

router = APIRouter()


# -- event streaming protocol (useStream in @langchain/react >= 1.0) -----------


def _protocol_error(command_id: Any, code: str, message: str) -> dict:
    return {"type": "error", "id": command_id, "error": code, "message": message}


@router.post("/threads/{thread_id}/stream/events")
async def thread_event_stream(thread_id: UUID, body: dict = Body(...)):
    channels = body.get("channels")
    if not isinstance(channels, list) or not channels:
        raise HTTPException(400, "channels is required and must be a non-empty array")
    bad = [repr(c) for c in channels if not is_supported_channel(c)]
    if bad:
        raise HTTPException(400, f"channels contains unsupported entries: {', '.join(bad[:5])}")
    namespaces = body.get("namespaces")
    if isinstance(namespaces, list):
        namespaces = tuple(
            tuple(ns) for ns in namespaces if isinstance(ns, list) and all(isinstance(p, str) for p in ns)
        ) or None
    else:
        namespaces = None
    depth = body.get("depth")
    depth = depth if isinstance(depth, int) and not isinstance(depth, bool) and depth >= 0 else None
    since = body.get("since")
    since = since if isinstance(since, int) and not isinstance(since, bool) and since >= 0 else None

    flt = Filter(frozenset(channels), namespaces, depth)
    # Clients may subscribe before run.start creates the thread; an existing one must be visible.
    filters = await authorize("threads", "read", {"thread_id": thread_id})
    thread = await server.db.get_thread(thread_id)
    if thread is not None and not matches(thread["metadata"], filters):
        raise HTTPException(404, f"Thread {thread_id} not found")
    await server.redis.ping()

    async def events():
        async for item in server.thread_events.subscribe(thread_id, flt, since):
            if item is None:
                yield b": heartbeat\r\n\r\n"
            else:
                yield sse(item.method, item.payload, item.seq)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/threads/{thread_id}/commands")
async def thread_command(thread_id: UUID, command: dict = Body(...)):
    command_id, method = command.get("id"), command.get("method")
    if not isinstance(command_id, int) or not isinstance(method, str):
        return JSON(
            _protocol_error(command_id, "invalid_argument", "Protocol commands must include an integer id and string method."),
            status_code=400,
        )
    params = command.get("params") if isinstance(command.get("params"), dict) else {}
    try:
        if method == "run.start":
            run = await _protocol_run_start(thread_id, params)
        elif method == "input.respond":
            run = await _protocol_input_respond(thread_id, params)
        elif method in ("subscription.subscribe", "subscription.unsubscribe", "subscription.reconnect", "agent.getTree"):
            return _protocol_error(command_id, "not_supported", f"{method} is only available over WebSocket, which this server does not support.")
        else:
            return _protocol_error(command_id, "unknown_command", f"Unknown command: {method}")
    except HTTPException as exc:
        code = "no_such_run" if exc.status_code == 404 else "invalid_argument"
        return _protocol_error(command_id, code, str(exc.detail))
    except _ProtocolError as exc:
        return _protocol_error(command_id, exc.code, str(exc))
    except (RunConflict, ValueError) as exc:
        return _protocol_error(command_id, "invalid_argument", str(exc))
    return {
        "type": "success",
        "id": command_id,
        "result": {"run_id": str(run["run_id"])},
        "meta": {"applied_through_seq": await server.thread_events.last_seq(thread_id)},
    }


class _ProtocolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


async def _ensure_thread(thread_id: UUID, metadata: dict, filters: dict | None) -> dict:
    thread = await server.db.get_thread(thread_id)
    if thread is None:  # protocol clients may mint the thread id themselves
        thread = await server.db.create_thread(thread_id, metadata, "do_nothing")
    if not matches(thread["metadata"], filters):
        raise HTTPException(404, f"Thread {thread_id} not found")
    return thread


async def _protocol_run_start(thread_id: UUID, params: dict) -> dict:
    if not params.get("assistant_id"):
        raise _ProtocolError("invalid_argument", "run.start requires an assistant_id.")
    assistant = await resolve_run_assistant(str(params["assistant_id"]))
    payload = {
        "input": params.get("input"),
        "config": params.get("config") or {},
        "context": params.get("context") or {},
        "metadata": params.get("metadata") or {},
        "multitask_strategy": params.get("multitaskStrategy") or params.get("multitask_strategy"),
        "protocol": "v2",
    }
    payload, filters = await authorize_run(thread_id, assistant, payload)
    await _ensure_thread(thread_id, payload["metadata"], filters)
    return await server.runs.create(thread_id, assistant, payload)


async def _protocol_input_respond(thread_id: UUID, params: dict) -> dict:
    entries = params.get("responses") if isinstance(params.get("responses"), list) else [params]
    if not entries or any(not isinstance(e, dict) or not isinstance(e.get("interrupt_id"), str) for e in entries):
        raise _ProtocolError("invalid_argument", "input.respond requires an interrupt_id for every response.")
    thread = await server.db.get_thread(thread_id)
    if thread is None:
        raise _ProtocolError("no_such_run", f"Thread {thread_id} not found")
    metadata = thread["metadata"] or {}
    assistant = await resolve_run_assistant(str(metadata.get("assistant_id") or metadata.get("graph_id") or ""))
    command: dict[str, Any] = {"resume": {e["interrupt_id"]: e.get("response") for e in entries}}
    if params.get("update") is not None:
        command["update"] = params["update"]
    if params.get("goto") is not None:
        command["goto"] = params["goto"]
    payload = {
        "command": command,
        "config": params.get("config") or {},
        "metadata": params.get("metadata") or {},
        "protocol": "v2",
    }
    payload, filters = await authorize_run(thread_id, assistant, payload)
    if not matches(metadata, filters):  # checked before revealing anything about its interrupts
        raise _ProtocolError("no_such_run", f"Thread {thread_id} not found")

    pending = {i.get("id") for items in (thread["interrupts"] or {}).values() for i in items}
    unknown = [e["interrupt_id"] for e in entries if e["interrupt_id"] not in pending]
    if unknown:
        raise _ProtocolError("no_such_interrupt", f"No pending interrupt with id {unknown[0]}")
    return await server.runs.create(thread_id, assistant, payload)
