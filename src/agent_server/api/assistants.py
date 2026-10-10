"""Assistants: the configured versions of each graph."""

import psycopg.errors
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Response

from ..auth import matches
from ..wire.schemas import graph_schemas
from .common import _uuid, assistant_out, authorize, page, paginated, resolve_assistant, server

router = APIRouter()


# -- assistants ---------------------------------------------------------------


@router.post("/assistants")
async def create_assistant(body: dict = Body(...)):
    if body.get("graph_id") not in server.graphs.graph_ids:
        raise HTTPException(404, f"Graph {body.get('graph_id')!r} not found")
    assistant_id = _uuid(body["assistant_id"], "assistant_id") if body.get("assistant_id") else uuid4()
    value = {
        "assistant_id": assistant_id,
        "graph_id": body["graph_id"],
        "config": body.get("config") or {},
        "context": body.get("context") or {},
        "metadata": body.get("metadata") or {},
        "if_exists": body.get("if_exists") or "raise",
        "name": body.get("name"),
    }
    filters = await authorize("assistants", "create", value)
    body = {**body, "metadata": value["metadata"]}
    try:
        row = await server.db.create_assistant(assistant_id, body, body.get("if_exists") or "raise")
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, f"Assistant {assistant_id} already exists") from None
    if not matches(row["metadata"], filters):  # if_exists=do_nothing found someone else's
        raise HTTPException(409, f"Assistant {assistant_id} already exists")
    return assistant_out(row)


@router.post("/assistants/search")
async def search_assistants(body: dict = Body(default_factory=dict)):
    filters = await authorize("assistants", "search", body)
    offset, limit = page(body)
    rows = await server.db.search_assistants({**body, "limit": limit + 1}, filters)
    return paginated(rows, offset, limit, assistant_out, body.get("select"))


@router.post("/assistants/count")
async def count_assistants(body: dict = Body(default_factory=dict)):
    body = {**body, "limit": 10_000, "offset": 0}
    filters = await authorize("assistants", "search", body)
    return len(await server.db.search_assistants(body, filters))


@router.get("/assistants/{assistant_id}")
async def get_assistant(assistant_id: str):
    return assistant_out(await resolve_assistant(assistant_id, "read"))


@router.patch("/assistants/{assistant_id}")
async def patch_assistant(assistant_id: str, body: dict = Body(...)):
    value = {k: body.get(k) for k in ("graph_id", "config", "context", "name", "version")}
    value["metadata"] = body.get("metadata") or {}
    current = await resolve_assistant(assistant_id, "update", value)
    body = {**body, "metadata": value["metadata"]}  # merged into the stored metadata
    row = await server.db.update_assistant(current["assistant_id"], body)
    return assistant_out(row)


@router.delete("/assistants/{assistant_id}", status_code=204)
async def delete_assistant(assistant_id: str):
    current = await resolve_assistant(assistant_id, "delete")
    await server.db.delete_assistant(current["assistant_id"])
    return Response(status_code=204)


def version_out(row: dict) -> dict:
    return {
        k: row[k]
        for k in ("assistant_id", "version", "graph_id", "config", "context", "metadata", "created_at", "name", "description")
    }


@router.post("/assistants/{assistant_id}/versions")
async def assistant_versions(assistant_id: str, body: dict = Body(default_factory=dict)):
    """Every version of the assistant, newest first."""
    assistant = await resolve_assistant(assistant_id, "read")
    rows = await server.db.assistant_versions(
        assistant["assistant_id"], body.get("metadata"), int(body.get("limit") or 10), int(body.get("offset") or 0)
    )
    return [version_out(r) for r in rows]


@router.post("/assistants/{assistant_id}/latest")
async def set_latest_version(assistant_id: str, body: dict = Body(...)):
    """Make one of the assistant's versions the one runs use."""
    version = body.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise HTTPException(422, "version must be an integer")
    assistant = await resolve_assistant(assistant_id, "update", {"version": version})
    row = await server.db.set_latest_assistant_version(assistant["assistant_id"], version)
    if row is None:
        raise HTTPException(404, f"Version {version} not found for assistant {assistant['assistant_id']}")
    return assistant_out(row)


def _xray(value: str | None) -> bool | int:
    if value in (None, "", "false", "False"):
        return False
    if value in ("true", "True"):
        return True
    if value.isdigit() and int(value) > 0:
        return int(value)
    raise HTTPException(422, "Invalid xray value")


@router.get("/assistants/{assistant_id}/graph")
async def assistant_graph(assistant_id: str, xray: str | None = None):
    assistant = await resolve_assistant(assistant_id, "read")
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
    try:
        drawable = await graph.aget_graph(xray=_xray(xray))
    except NotImplementedError:
        raise HTTPException(422, "The graph does not support visualization") from None
    out = drawable.to_json()
    for node in out.get("nodes", []):  # as in langgraph-api: node data without its internal id
        if isinstance(node.get("data"), dict):
            node["data"].pop("id", None)
    return out


@router.get("/assistants/{assistant_id}/subgraphs")
@router.get("/assistants/{assistant_id}/subgraphs/{namespace}")
async def assistant_subgraphs(assistant_id: str, namespace: str | None = None, recurse: str = "false"):
    """Schemas of the graph's subgraphs, by namespace."""
    assistant = await resolve_assistant(assistant_id, "read")
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
    try:
        return {
            ns: graph_schemas(subgraph)
            async for ns, subgraph in graph.aget_subgraphs(namespace=namespace, recurse=recurse in ("true", "True"))
        }
    except NotImplementedError:
        raise HTTPException(422, "The graph does not support visualization") from None


@router.get("/assistants/{assistant_id}/schemas")
async def assistant_schemas(assistant_id: str):
    assistant = await resolve_assistant(assistant_id, "read")
    graph = await server.graphs.get(assistant["graph_id"], assistant["config"])
    return {"graph_id": assistant["graph_id"], **graph_schemas(graph)}
