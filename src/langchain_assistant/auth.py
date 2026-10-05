"""Custom auth for the agent server, following https://docs.langchain.com/langsmith/auth.

Per caller: every request carries the end user's own token (``Authorization: Bearer <token>``),
which is verified with the identity provider. Each user then only sees their own threads, runs
and store items (the docs' "single-owner resources" and "isolate store per user" patterns).
"""

import os

import httpx
from langgraph_sdk import Auth

auth = Auth()

# The provider's OIDC userinfo endpoint (Keycloak, Auth0, Cognito, Entra ID, Google, ...);
# it answers 200 with the user's claims for a valid access token.
AUTH_USERINFO_URL = os.environ["AUTH_USERINFO_URL"]

_provider = httpx.AsyncClient(timeout=10)


@auth.authenticate
async def get_current_user(authorization: str | None) -> Auth.types.MinimalUserDict:
    """Validate the caller's bearer token with the identity provider."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise Auth.exceptions.HTTPException(
            status_code=401, detail="Missing bearer token", headers={"WWW-Authenticate": "Bearer"}
        )
    try:
        response = await _provider.get(AUTH_USERINFO_URL, headers={"Authorization": authorization})
    except httpx.HTTPError as exc:
        raise Auth.exceptions.HTTPException(status_code=503, detail=f"Identity provider unavailable: {exc}") from None
    if response.status_code != 200:
        raise Auth.exceptions.HTTPException(
            status_code=401, detail="Invalid token", headers={"WWW-Authenticate": "Bearer"}
        )
    user = response.json()
    return {
        "identity": user.get("sub") or user["id"],  # unique user id
        "display_name": user.get("name") or user.get("email") or user.get("sub") or user["id"],
        "email": user.get("email"),
        "is_authenticated": True,
    }


@auth.on
async def owner_only(ctx: Auth.types.AuthContext, value: dict):
    """Single-owner resources: stamp the owner on creation, filter everything else by it."""
    metadata = value.setdefault("metadata", {})
    metadata["owner"] = ctx.user.identity
    return {"owner": ctx.user.identity}


@auth.on.assistants.read
async def read_assistants(ctx: Auth.types.AuthContext, value: dict):
    """The graph's default assistant is created by the server, without an owner: let everyone use it."""
    return None


@auth.on.assistants.search
async def search_assistants(ctx: Auth.types.AuthContext, value: dict):
    return None


@auth.on.store
async def scope_store(ctx: Auth.types.AuthContext, value: Auth.types.on.store.value):
    """Isolate store data per user by prefixing namespaces with the user's identity."""
    namespace = tuple(value["namespace"]) if value.get("namespace") else ()
    if not namespace or namespace[0] != ctx.user.identity:
        namespace = (ctx.user.identity, *namespace)
    value["namespace"] = namespace
