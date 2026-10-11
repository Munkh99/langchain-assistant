"""``/a2a/{assistant_id}``: every assistant as an A2A agent (JSON-RPC 2.0, protocol 1.0), as in langgraph-api.

Methods: SendMessage, SendStreamingMessage, GetTask, CancelTask, ListTasks and
GetExtendedAgentCard; the v0.x names message/send, message/stream, tasks/get and
tasks/cancel also work and answer in the v0.x format. Every call runs through the same
auth as the REST API; ``http.disable_a2a`` in langgraph.json turns A2A off.
"""

import json
import logging
import os
from uuid import UUID

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from ...wire import serde
from ..common import JSON, sse, server
from .card import agent_card
from .convert import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    A2AError,
    to_legacy,
)
from .tasks import Internal, cancel_task, get_task, list_tasks, send_message, stream_message

logger = logging.getLogger("agent_server.a2a")
router = APIRouter()

METHODS = ("SendMessage", "SendStreamingMessage", "GetTask", "CancelTask", "ListTasks", "GetExtendedAgentCard")
LEGACY_METHODS = {
    "message/send": "SendMessage",
    "message/stream": "SendStreamingMessage",
    "tasks/get": "GetTask",
    "tasks/cancel": "CancelTask",
}
# Line separators that would end an SSE data line early.
_SSE_UNSAFE = ((b"\xc2\x85", b"\\u0085"), (b"\xe2\x80\xa8", b"\\u2028"), (b"\xe2\x80\xa9", b"\\u2029"))


def _disabled() -> bool:
    return bool(server.settings.http.get("disable_a2a"))


def _rpc_error(id_, code: int, message: str) -> JSON:
    return JSON({"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}})


def _accepts(header: str, media_type: str) -> bool:
    for item in header.split(","):
        accepted = item.split(";")[0].strip().lower()
        if accepted in ("*/*", media_type) or (accepted.endswith("/*") and media_type.startswith(accepted[:-1])):
            return True
    return False


def _sse_event(payload: dict) -> bytes:
    data = serde.dumpb(payload)
    for raw, escaped in _SSE_UNSAFE:
        data = data.replace(raw, escaped)
    return sse("message", data)


async def _card(params: dict, assistant_id: str, request: Request) -> dict:
    return await agent_card(assistant_id, request)


HANDLERS = {
    "SendMessage": lambda params, aid, request: send_message(params, aid, request.headers),
    "GetTask": lambda params, aid, request: get_task(params, aid, request.headers),
    "CancelTask": lambda params, aid, request: cancel_task(params, aid, request.headers),
    "ListTasks": lambda params, aid, request: list_tasks(params, aid, request.headers),
    "GetExtendedAgentCard": _card,
}


@router.post("/a2a/{assistant_id}")
@router.post("/a2a/{assistant_id}/", include_in_schema=False)
async def a2a_post(assistant_id: str, request: Request):
    if _disabled():
        return Response(status_code=404)
    try:
        message = json.loads(await request.body())
    except ValueError:
        return _rpc_error(None, PARSE_ERROR, "Invalid JSON payload")
    if not isinstance(message, dict):
        return _rpc_error(None, INVALID_REQUEST, "Invalid message format: expected object")
    if message.get("jsonrpc") != "2.0":
        return _rpc_error(
            message.get("id"), INVALID_REQUEST, "Invalid JSON-RPC message: missing or invalid jsonrpc version"
        )
    id_, method = message.get("id"), message.get("method")
    legacy = isinstance(method, str) and method in LEGACY_METHODS
    if legacy:
        method = LEGACY_METHODS[method]
    if id_ is not None and not isinstance(id_, (str, int, float)):
        return _rpc_error(None, INVALID_REQUEST, "Invalid JSON-RPC request: 'id' must be a string, number, or null")
    if method is not None and not isinstance(method, str):
        return _rpc_error(id_, METHOD_NOT_FOUND, "Method not found: method must be a string")
    if method is not None and method not in METHODS:
        return _rpc_error(id_, METHOD_NOT_FOUND, f"Method not found: {method}")
    streaming = method == "SendStreamingMessage"
    params = message.get("params", {})
    if method in ("SendMessage", "SendStreamingMessage"):
        if not isinstance(params, dict):
            return _rpc_error(id_, INVALID_PARAMS, "Invalid params: must be an object")
        if not params.get("message") or not isinstance(params["message"], dict):
            return _rpc_error(id_, INVALID_PARAMS, "Missing or invalid 'message' in params")
    if not _accepts(request.headers.get("accept", ""), "text/event-stream" if streaming else "application/json"):
        detail = "text/event-stream for streaming" if streaming else "application/json"
        return JSON({"error": f"Accept header must include {detail}"}, status_code=400)

    if id_ is None:  # notifications are not executed
        return _rpc_error(None, INVALID_REQUEST, "Invalid message format: must be a JSON-RPC request or notification")
    if not method:
        if "result" in message or "error" in message:
            return Response(status_code=202)  # a response to us: nothing to do
        return _rpc_error(id_, INVALID_REQUEST, "Invalid JSON-RPC request: missing 'method' field")
    try:
        aid = str(UUID(assistant_id))
    except ValueError:
        return _rpc_error(id_, INVALID_PARAMS, "Invalid assistant ID: must be a UUID")
    if method != "GetExtendedAgentCard" and not isinstance(params, dict):
        # langgraph-api fails with HTTP 500 here; a JSON-RPC error is more useful.
        return _rpc_error(id_, INVALID_PARAMS, "Invalid params: must be an object")

    def envelope(payload: dict) -> dict:
        body = {"jsonrpc": "2.0", "id": id_, **payload}
        return to_legacy(body) if legacy else body

    if streaming:
        async def events():
            async for payload in stream_message(params, aid, request.headers):
                yield b": heartbeat\r\n\r\n" if payload is None else _sse_event(envelope(payload))

        # Content-Type set by hand: Starlette would add "; charset=utf-8", langgraph-api doesn't.
        return StreamingResponse(events(), headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                                    "X-Accel-Buffering": "no"})
    try:
        payload = {"result": await HANDLERS[method](params, aid, request)}
    except A2AError as exc:
        payload = {"error": exc.body()}
    except Internal as exc:
        payload = {"error": {"code": INTERNAL_ERROR, "message": str(exc)}}
    except Exception:  # noqa: BLE001 - answered as a JSON-RPC error
        logger.exception("A2A %s failed (assistant %s)", method, aid)
        payload = {"error": {"code": INTERNAL_ERROR, "message": "Internal server error"}}
    return JSON(envelope(payload))


# -- agent cards ----------------------------------------------------------------------


async def _card_response(assistant_id: str, request: Request) -> Response:
    if _disabled():
        return Response(status_code=404)
    try:
        return JSON(await agent_card(assistant_id, request))
    except A2AError as exc:
        return JSON({"error": {"code": INVALID_PARAMS, "message": exc.message}}, status_code=400)
    except Exception:  # noqa: BLE001
        logger.exception("Could not build the agent card of assistant %s", assistant_id)
        return JSON({"error": {"code": INTERNAL_ERROR, "message": "Internal server error"}}, status_code=500)


@router.get("/a2a/{assistant_id}")
@router.get("/a2a/{assistant_id}/", include_in_schema=False)
@router.get("/a2a/{assistant_id}/.well-known/agent-card.json")
@router.get("/a2a/{assistant_id}/.well-known/agent.json")
async def a2a_card(assistant_id: str, request: Request):
    return await _card_response(assistant_id, request)


@router.api_route("/a2a/{assistant_id}", methods=["DELETE", "HEAD"], include_in_schema=False)
@router.api_route("/a2a/{assistant_id}/", methods=["DELETE", "HEAD"], include_in_schema=False)
async def a2a_not_allowed(assistant_id: str):
    return Response(status_code=405 if not _disabled() else 404)


@router.get("/.well-known/agent-card.json")
async def root_card(request: Request, assistant_id: str | None = None):
    assistant_id = assistant_id or os.getenv("DEFAULT_A2A_ASSISTANT_ID")
    if not assistant_id:
        if _disabled():
            return Response(status_code=404)
        return JSON({"error": {"code": INVALID_PARAMS, "message": "Missing required query parameter: assistant_id"}},
                    status_code=400)
    return await _card_response(assistant_id, request)
