"""``/mcp``: every assistant as an MCP tool, over Streamable HTTP (JSON-RPC), as in langgraph-api.

``tools/list`` names each tool after its assistant; LangChain message arrays in the input
schema become one string (the user message), which is easier for an LLM to fill in.
``tools/call`` runs the assistant statelessly and returns its output as text. Requests go
through the same auth as the rest of the API; ``http.disable_mcp`` in langgraph.json turns it off.
"""

import json
import logging
import re
from typing import Any

import orjson
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from .. import __version__
from ..wire.schemas import graph_schemas
from .common import authorize, server
from .runs import _create_run, _last_values

logger = logging.getLogger("agent_server.mcp")
router = APIRouter()

SUPPORTED_PROTOCOL_VERSIONS = frozenset(("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"))
LATEST_PROTOCOL_VERSION = "2025-11-25"
INVALID_PARAMS, METHOD_NOT_FOUND = -32602, -32601
PAGE_SIZE, MAX_ASSISTANTS = 100, 1000

_INVALID_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_\-.]")
MESSAGE_TYPES = {
    f"{kind}{suffix}"
    for kind in ("AI", "Human", "Chat", "System", "Function", "Tool")
    for suffix in ("Message", "MessageChunk")
}
SUPPORT_TYPES = {"ToolCall", "ToolCallChunk", "InvalidToolCall", "UsageMetadata", "InputTokenDetails", "OutputTokenDetails"}


def tool_name(name: str) -> str:
    """An MCP tool name (``^[a-zA-Z0-9_\\-.]{1,128}$``) for an assistant name."""
    return _INVALID_NAME_CHARS.sub("", re.sub(r"\s+", "_", name.strip()))[:128]


def _is_message_list(prop: dict) -> bool:
    items = prop.get("items", {}) if prop.get("type") == "array" else {}
    refs = [c.get("$ref", "") for c in items.get("oneOf") or items.get("anyOf") or []]
    return any(ref.removeprefix("#/$defs/") in MESSAGE_TYPES for ref in refs if ref.startswith("#/$defs/"))


def simplify_schema(schema: dict) -> dict:
    """Replace LangChain message lists with a plain string, and drop their definitions."""
    defs = schema.get("$defs")
    if defs and set(defs) & MESSAGE_TYPES:
        for name in MESSAGE_TYPES | SUPPORT_TYPES:
            defs.pop(name, None)
        if not defs:
            del schema["$defs"]
        for key, prop in (schema.get("properties") or {}).items():
            if _is_message_list(prop):
                schema["properties"][key] = {
                    "type": "string",
                    "title": prop.get("title", key),
                    "description": "The user message to send to the agent.",
                }
    schema.setdefault("type", "object")
    return schema


async def _assistants(offset: int, limit: int) -> list[dict]:
    filters = await authorize("assistants", "search", {"limit": limit, "offset": offset})
    return await server.db.search_assistants({"limit": limit, "offset": offset}, filters)


async def _tools_list(params: dict) -> dict:
    try:
        cursor = int(params.get("cursor") or 0)
    except (TypeError, ValueError):
        cursor = 0
    assistants = await _assistants(cursor, PAGE_SIZE)
    tools, seen = [], set()
    for assistant in assistants:
        name = tool_name(assistant["name"])
        if name in seen:
            logger.warning("Two assistants map to MCP tool %r; listing the first", name)
            continue
        seen.add(name)
        try:
            graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
            input_schema = graph_schemas(graph)["input_schema"]
            if input_schema is None:
                raise ValueError("no input schema")
        except Exception as exc:  # noqa: BLE001 - skip that assistant, list the rest
            logger.warning("Leaving assistant %s out of MCP tools: %s", assistant["assistant_id"], exc)
            continue
        tools.append({
            "name": name,
            "title": assistant["name"],
            "description": assistant.get("description") or f"Tool based on the {assistant['name']} assistant",
            "inputSchema": simplify_schema(input_schema),
            "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        })
    result: dict[str, Any] = {"tools": tools}
    if len(assistants) == PAGE_SIZE:
        result["nextCursor"] = cursor + PAGE_SIZE
    return {"result": result}


async def _tools_call(params: dict) -> dict:
    name = params.get("name")
    found = [a for a in await _assistants(0, MAX_ASSISTANTS) if name and tool_name(a["name"]) == name]
    if len(found) != 1:
        message = "Multiple tools found with the same name." if found else f"Unknown tool: {name}"
        return {"error": {"code": INVALID_PARAMS, "message": message}}
    run = await _create_run(None, {
        "assistant_id": str(found[0]["assistant_id"]),
        "input": params.get("arguments") or {},
        "context": params.get("context"),
    })
    await server.runs.join(run["run_id"])
    value = orjson.loads(await _last_values(run["run_id"])())
    if isinstance(value, dict) and "__error__" in value:
        return {"result": {"isError": True, "content": [{"type": "text", "text": value["__error__"].get("error", "Error")}]}}
    return {"result": {"content": [{"type": "text", "text": repr(value)}]}}


def _error(message: str, status_code: int) -> Response:
    return JSONResponse({"error": message}, status_code=status_code)


@router.get("/mcp")
async def mcp_get():
    return Response(status_code=405)  # no server-initiated stream


@router.delete("/mcp")
async def mcp_delete():
    return Response(status_code=404)  # sessionless: nothing to end


@router.post("/mcp")
async def mcp_post(request: Request):
    if server.settings.http.get("disable_mcp"):
        return Response(status_code=404)
    try:
        message = json.loads(await request.body())
    except ValueError:
        return _error("Invalid JSON", 400)
    accept = request.headers.get("accept", "")
    if "application/json" not in accept and "text/event-stream" not in accept:
        return _error("Accept header must include application/json or text/event-stream", 400)
    if not isinstance(message, dict):
        return _error("Invalid message format.", 400)
    if message.get("jsonrpc") != "2.0":
        return _error("Invalid JSON-RPC message. Missing or invalid jsonrpc version.", 400)
    id_, method = message.get("id"), message.get("method")
    if id_ is None or not method:  # a notification, or a response to us
        if id_ is None and not method:
            return _error("Invalid message format: not a JSON-RPC request, response or notification.", 400)
        return Response(status_code=202)
    params = message.get("params") or {}
    if method == "initialize":
        requested = params.get("protocolVersion", LATEST_PROTOCOL_VERSION)
        outcome = {"result": {
            "protocolVersion": requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "LangGraph", "version": __version__},
        }}
    elif method == "ping":
        outcome = {"result": {}}
    elif method == "tools/list":
        outcome = await _tools_list(params)
    elif method == "tools/call":
        outcome = await _tools_call(params)
    else:
        outcome = {"error": {"code": METHOD_NOT_FOUND, "message": f"Method not found: {method}"}}
    return JSONResponse({"jsonrpc": "2.0", "id": id_, **outcome})

