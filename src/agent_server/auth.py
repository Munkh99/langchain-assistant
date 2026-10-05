"""Custom auth, as in LangSmith Deployment (https://docs.langchain.com/langsmith/auth).

``langgraph.json`` points at a ``langgraph_sdk.Auth`` instance::

    "auth": {"path": "./src/my_app/auth.py:auth"}

``@auth.authenticate`` runs on every request and returns the caller. For each
resource action the most specific ``@auth.on`` handler then decides: it may add
metadata to what is being created, return a metadata filter that limits what the
caller can see, or raise to deny. Store handlers rewrite ``value["namespace"]``.
"""

import inspect
from collections.abc import Callable, Mapping
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any

from langgraph_sdk import Auth
from langgraph_sdk.auth.exceptions import HTTPException as AuthHTTPException
from langgraph_sdk.auth.types import AuthContext
from starlette.requests import Request
from starlette.routing import Match

from .graphs import import_export

AUTHENTICATE_PARAMS = ("request", "path", "method", "path_params", "query_params", "headers", "authorization")

_current_user: ContextVar["AuthUser | None"] = ContextVar("agent_server_auth_user", default=None)


class AuthUser(dict):
    """The authenticated caller: everything ``@auth.authenticate`` returned.

    Reads like the official server's user object, both as attributes
    (``user.identity``) and as a mapping (``user["identity"]``, custom fields).
    """

    @property
    def identity(self) -> str:
        return self["identity"]

    @property
    def display_name(self) -> str:
        return self.get("display_name") or self["identity"]

    @property
    def is_authenticated(self) -> bool:
        return self.get("is_authenticated", True)

    @property
    def permissions(self) -> list[str]:
        return list(self.get("permissions") or [])

    @classmethod
    def coerce(cls, result: Any) -> "AuthUser":
        if isinstance(result, str):
            data: dict[str, Any] = {"identity": result}
        elif isinstance(result, Mapping):
            data = dict(result)
        elif hasattr(result, "identity"):
            data = {
                name: getattr(result, name)
                for name in ("identity", "display_name", "is_authenticated", "permissions")
                if hasattr(result, name)
            }
        else:
            raise TypeError(f"@auth.authenticate must return a user dict, user object or identity string, got {result!r}")
        if not isinstance(data.get("identity"), str) or not data["identity"]:
            raise TypeError("@auth.authenticate must return a user with a non-empty string 'identity'")
        data.setdefault("display_name", data["identity"])
        data.setdefault("is_authenticated", True)
        data["permissions"] = list(data.get("permissions") or [])
        return cls(data)


def current_user() -> AuthUser | None:
    return _current_user.get()


def set_current_user(user: AuthUser | None) -> Token:
    return _current_user.set(user)


def reset_current_user(token: Token) -> None:
    _current_user.reset(token)


class Authorizer:
    """Runs the handlers of a ``langgraph_sdk.Auth`` the way Agent Server does."""

    def __init__(self, auth: Auth):
        if not isinstance(auth, Auth):
            raise TypeError(f"The auth path must point at a langgraph_sdk.Auth instance, got {type(auth).__name__}")
        if auth._authenticate_handler is None:
            raise ValueError("The Auth instance has no @auth.authenticate handler")
        self._auth = auth
        self._authenticate = auth._authenticate_handler
        params = inspect.signature(self._authenticate).parameters
        unknown = [name for name in params if name not in AUTHENTICATE_PARAMS]
        if unknown:
            raise ValueError(
                f"@auth.authenticate takes unsupported parameter(s) {unknown}; choose from {list(AUTHENTICATE_PARAMS)}"
            )
        self._wanted = list(params)

    # -- authentication -------------------------------------------------------

    async def authenticate(self, request: Request) -> AuthUser:
        """Return the caller, or raise ``Auth.exceptions.HTTPException`` (401 by default)."""
        available: dict[str, Callable[[], Any]] = {
            "request": lambda: request,
            "path": lambda: request.url.path,
            "method": lambda: request.method,
            "path_params": lambda: _path_params(request),
            "query_params": lambda: dict(request.query_params),
            "headers": lambda: dict(request.headers.raw),
            "authorization": lambda: request.headers.get("authorization"),
        }
        kwargs = {name: available[name]() for name in self._wanted}
        try:
            result = self._authenticate(**kwargs)
            if inspect.isawaitable(result):
                result = await result
        except AssertionError as exc:
            raise AuthHTTPException(status_code=401, detail=str(exc) or "Unauthorized") from None
        user = AuthUser.coerce(result)
        if not user.is_authenticated:
            raise AuthHTTPException(status_code=401)
        return user

    # -- authorization ----------------------------------------------------------

    def handler_for(self, resource: str, action: str) -> Callable | None:
        """The most specific handler: resource+action, then resource, then action, then global."""
        handlers = self._auth._handlers
        for key in ((resource, action), (resource, "*"), ("*", action)):
            if key in handlers:
                return handlers[key][-1]
        return self._auth._global_handlers[-1] if self._auth._global_handlers else None

    async def authorize(self, user: AuthUser | None, resource: str, action: str, value: dict) -> dict | None:
        """Run the handler for this action. Returns a metadata filter, or None for "everything".

        The handler may mutate ``value`` (e.g. add ``metadata`` or rewrite ``namespace``);
        callers must use ``value`` afterwards. ``False`` from the handler means 403.
        """
        handler = self.handler_for(resource, action)
        if handler is None:
            return None
        if user is None:  # every non-exempt route is authenticated first
            raise AuthHTTPException(status_code=401)
        if "metadata" in value and value["metadata"] is None:  # handlers expect a dict to add to
            value["metadata"] = {}
        ctx = AuthContext(permissions=user.permissions, user=user, resource=resource, action=action)
        result = await handler(ctx=ctx, value=value)
        if result is None or result is True:
            return None
        if result is False:
            raise AuthHTTPException(status_code=403, detail="Forbidden")
        if isinstance(result, Mapping):
            return dict(result) or None
        raise TypeError(f"Auth handler {handler.__name__} returned {result!r}; expected None, a bool or a filter dict")


def load_authorizer(auth_config: Any, base_dir: Path) -> Authorizer | None:
    """Build the authorizer from ``langgraph.json``'s ``auth`` section (None when not configured)."""
    if not auth_config:
        return None
    path = auth_config.get("path") if isinstance(auth_config, Mapping) else None
    if not path:
        return None
    return Authorizer(import_export(path, base_dir, "agent_server_auth", "auth.path"))


def _path_params(request: Request) -> dict[str, str]:
    """Path params of the route this request will hit (middleware runs before routing)."""
    for route in request.app.router.routes:
        match, child_scope = route.matches(request.scope)
        if match == Match.FULL:
            return {k: str(v) for k, v in child_scope.get("path_params", {}).items()}
    return {}


# -- metadata filters -----------------------------------------------------------
# A filter maps metadata keys to a value (exact match), {"$eq": value} or
# {"$contains": item_or_items}; several keys are ANDed.


def _conditions(filters: Mapping[str, Any]):
    for key, spec in filters.items():
        if isinstance(spec, Mapping) and len(spec) == 1 and next(iter(spec)).startswith("$"):
            op, operand = next(iter(spec.items()))
            if op not in ("$eq", "$contains"):
                raise ValueError(f"Unsupported auth filter operator {op!r} (use $eq or $contains)")
            yield key, op, operand
        else:
            yield key, "$eq", spec


def matches(metadata: Mapping[str, Any] | None, filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    metadata = metadata or {}
    for key, op, operand in _conditions(filters):
        if key not in metadata:
            return False
        stored = metadata[key]
        if op == "$eq":
            if stored != operand:
                return False
        else:
            if not isinstance(stored, list):
                return False
            wanted = operand if isinstance(operand, list) else [operand]
            if any(item not in stored for item in wanted):
                return False
    return True


def filter_sql(filters: Mapping[str, Any] | None, column: str = "metadata") -> tuple[list[str], list[Any]]:
    """SQL conditions (and their params) equivalent to :func:`matches` on a jsonb column."""
    from .storage.db import _json  # local: storage imports nothing from here

    where: list[str] = []
    params: list[Any] = []
    for key, op, operand in _conditions(filters or {}):
        if op == "$eq":
            where.append(f"{column} -> %s = %s::jsonb")
            params += [key, _json(operand)]
        else:
            wanted = operand if isinstance(operand, list) else [operand]
            where.append(f"jsonb_typeof({column} -> %s) = 'array' AND {column} -> %s @> %s::jsonb")
            params += [key, key, _json(wanted)]
    return where, params
