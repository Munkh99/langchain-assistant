"""JSON serialization compatible with the LangGraph Agent Server wire format."""

import dataclasses
import uuid
from base64 import b64encode
from collections import deque
from datetime import timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

import orjson

_OPTIONS = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY


def _default(obj: Any) -> Any:
    # Order matters: pydantic models (LangChain messages) first, then namedtuples
    # (Send, PregelTask) before plain dataclasses (Interrupt).
    if hasattr(obj, "model_dump") and not isinstance(obj, type):
        return obj.model_dump()
    if hasattr(obj, "_asdict") and not isinstance(obj, type):
        return obj._asdict()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if isinstance(obj, BaseException):
        return {"error": type(obj).__name__, "message": str(obj)}
    if isinstance(obj, (set, frozenset, deque)):
        return list(obj)
    if isinstance(obj, timedelta):
        return obj.total_seconds()
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (uuid.UUID, Path)):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (bytes, bytearray)):
        return b64encode(obj).decode()
    # Never fail a stream because of an exotic object in metadata.
    return repr(obj)


def dumpb(obj: Any) -> bytes:
    return orjson.dumps(obj, default=_default, option=_OPTIONS)


def dumps(obj: Any) -> str:
    return dumpb(obj).decode()


def to_jsonable(obj: Any) -> Any:
    """Round-trip through JSON so the result only contains plain types."""
    return orjson.loads(dumpb(obj))


def loads(data: bytes | str) -> Any:
    return orjson.loads(data)
