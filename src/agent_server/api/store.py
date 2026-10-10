"""Long-term memory store (backed by langgraph's AsyncPostgresStore)."""

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Response

from .common import authorize, server

router = APIRouter()


# -- store --------------------------------------------------------------------


def _namespace(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(p for p in value.split(".") if p)
    return tuple(value or ())


async def _authorize(action: str, value: dict) -> dict:
    """Store handlers scope access by rewriting ``value["namespace"]`` (no metadata filters)."""
    await authorize("store", action, value)
    value["namespace"] = _namespace(value.get("namespace"))
    return value


@router.put("/store/items", status_code=204)
async def put_item(body: dict = Body(...)):
    value = await _authorize(
        "put",
        {"namespace": _namespace(body.get("namespace")), "key": body["key"], "value": body["value"], "index": body.get("index")},
    )
    await server.store.aput(
        value["namespace"],
        value["key"],
        value["value"],
        index=value["index"],
        **({"ttl": body["ttl"]} if body.get("ttl") is not None else {}),
    )
    return Response(status_code=204)


@router.get("/store/items")
async def get_item(key: str, namespace: str = "", refresh_ttl: bool | None = None):
    value = await _authorize("get", {"namespace": _namespace(namespace), "key": key})
    item = await server.store.aget(value["namespace"], value["key"], refresh_ttl=refresh_ttl)
    return item.dict() if item else None  # a missing item is `null`, as on the official server


@router.delete("/store/items", status_code=204)
async def delete_item(body: dict = Body(...)):
    value = await _authorize("delete", {"namespace": _namespace(body.get("namespace")), "key": body["key"]})
    await server.store.adelete(value["namespace"], value["key"])
    return Response(status_code=204)


@router.post("/store/items/search")
async def search_items(body: dict = Body(default_factory=dict)):
    value = await _authorize(
        "search",
        {
            "namespace": _namespace(body.get("namespace_prefix")),
            "filter": body.get("filter"),
            "limit": int(body.get("limit") or 10),
            "offset": int(body.get("offset") or 0),
            "query": body.get("query"),
        },
    )
    items = await server.store.asearch(
        value["namespace"],
        query=value["query"],
        filter=value["filter"],
        limit=value["limit"],
        offset=value["offset"],
        refresh_ttl=body.get("refresh_ttl"),
    )
    return {"items": [i.dict() for i in items]}


@router.post("/store/namespaces")
async def list_namespaces(body: dict = Body(default_factory=dict)):
    value = await _authorize(
        "list_namespaces",
        {
            "namespace": _namespace(body.get("prefix")),
            "suffix": _namespace(body.get("suffix")) or None,
            "max_depth": body.get("max_depth"),
            "limit": int(body.get("limit") or 100),
            "offset": int(body.get("offset") or 0),
        },
    )
    namespaces = await server.store.alist_namespaces(
        prefix=value["namespace"] or None,
        suffix=value["suffix"],
        max_depth=value["max_depth"],
        limit=value["limit"],
        offset=value["offset"],
    )
    return {"namespaces": namespaces}
