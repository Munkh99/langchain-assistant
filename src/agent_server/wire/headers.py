"""Which request headers a run sees in ``config["configurable"]``, as in langgraph-api 0.16.

- ``langsmith-trace`` (and the LangSmith keys in ``baggage``) always pass, so traces nest.
- Other headers pass only when ``langgraph.json`` ``http.configurable_headers.includes``
  matches them and ``excludes`` doesn't; patterns support ``*`` only.
- Credentials never pass.
"""

import json
import re
import urllib.parse
from collections.abc import Mapping
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

# The current request's headers (set by a middleware); runs copy the configured ones.
request_headers: ContextVar[Mapping[str, str]] = ContextVar("agent_server_request_headers", default={})

NEVER = frozenset({"authorization", "x-api-key", "x-service-key", "x-tenant-id"})
BAGGAGE_KEYS = ("langsmith-metadata", "langsmith-tags", "langsmith-project")


@lru_cache(maxsize=256)
def _pattern(pattern: str) -> re.Pattern[str]:
    return re.compile("".join(".*" if c == "*" else re.escape(c) for c in pattern.lower()) + r"\Z", re.S)


def _matches(key: str, patterns) -> bool:
    return any(_pattern(p).match(key) for p in patterns or ())


def _baggage(value: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in value.split(","):
        key, sep, raw = item.strip().partition("=")
        if not sep or key not in BAGGAGE_KEYS:
            continue
        text = urllib.parse.unquote(raw)
        if key == "langsmith-metadata":
            try:
                out[key] = json.loads(text)
            except ValueError:
                continue
        elif key == "langsmith-tags":
            out[key] = text.split(",")
        else:
            out[key] = text
    return out


def configurable_headers(headers: Mapping[str, str], config: Mapping[str, Any] | None) -> dict[str, Any]:
    """``config``: the ``http.configurable_headers`` section (``includes`` / ``excludes``)."""
    config = config or {}
    includes = config.get("includes") or config.get("include")
    excludes = config.get("excludes") or config.get("exclude")
    out: dict[str, Any] = {}
    for key, value in headers.items():
        key = key.lower()
        if key == "langsmith-trace":
            out[key] = value
            out.update({k: v for k, v in _baggage(headers.get("baggage", "")).items() if k not in out})
        elif key not in NEVER and _matches(key, includes) and not _matches(key, excludes):
            out[key] = value
    return out
