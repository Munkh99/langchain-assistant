"""Custom auth for the server tests: the docs' single-owner pattern, keyed by bearer token.

``Authorization: Bearer <user>`` authenticates as ``<user>``; ``Bearer admin`` also gets
the ``assistants:write`` permission. ``eve`` may only read her own assistants.
"""

from langgraph_sdk import Auth

auth = Auth()
USERS = {"alice", "bob", "admin", "eve"}


@auth.authenticate
async def authenticate(authorization: str | None, path: str, path_params: dict) -> Auth.types.MinimalUserDict:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or token not in USERS:
        raise Auth.exceptions.HTTPException(status_code=401, detail="Invalid token")
    permissions = ["assistants:write"] if token == "admin" else []
    return {"identity": token, "permissions": permissions, "team": f"team-{token}", "seen_path": path}


@auth.on
async def owner_only(ctx: Auth.types.AuthContext, value: dict):
    metadata = value.setdefault("metadata", {})
    metadata["owner"] = ctx.user.identity
    return {"owner": ctx.user.identity}


@auth.on.assistants.read
async def read_assistants(ctx: Auth.types.AuthContext, value: dict):
    return {"owner": ctx.user.identity} if ctx.user.identity == "eve" else None


@auth.on.assistants.search
async def search_assistants(ctx: Auth.types.AuthContext, value: dict):
    return True


@auth.on.assistants.delete
async def delete_assistants(ctx: Auth.types.AuthContext, value: dict):
    return "assistants:write" in ctx.permissions


@auth.on.store
async def scope_store(ctx: Auth.types.AuthContext, value: Auth.types.on.store.value):
    namespace = tuple(value["namespace"]) if value.get("namespace") else ()
    if not namespace or namespace[0] != ctx.user.identity:
        namespace = (ctx.user.identity, *namespace)
    value["namespace"] = namespace
