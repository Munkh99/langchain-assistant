"""JSON schemas of a graph, in the shape langgraph-api returns from /assistants/{id}/schemas."""

import logging
import warnings
from typing import Any

from langgraph.pregel import Pregel
from pydantic import TypeAdapter, create_model

logger = logging.getLogger("agent_server.schemas")

# Set by the server, not by callers, so not part of the config schema.
INTERNAL_CONFIG_KEYS = ("__pregel_checkpointer", "__pregel_store", "checkpoint_id", "checkpoint_ns", "thread_id")


def _config_schema(graph: Pregel) -> dict:
    """Only the ``configurable`` part of the config, or ``{}`` if the graph declares none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # config_schema() is deprecated for context
        model = graph.config_schema()
    fields = getattr(model, "model_fields", None) or {}
    if "configurable" not in fields:
        return {}
    schema = TypeAdapter(fields["configurable"].annotation).json_schema()
    for key in INTERNAL_CONFIG_KEYS:
        schema.get("properties", {}).pop(key, None)
    if getattr(graph, "config_type", None) is not None and hasattr(graph.config_type, "__name__"):
        schema["title"] = graph.config_type.__name__
    return schema


def _state_schema(graph: Pregel) -> dict:
    """Every state channel as an optional field of the type it accepts as an update."""
    fields: dict[str, Any] = {}
    for name in graph.stream_channels_list:
        update_type = graph.channels[name].UpdateType
        try:
            TypeAdapter(update_type).json_schema()
            fields[name] = (update_type, None)
        except Exception:  # noqa: BLE001 - not every Python type has a JSON schema
            fields[name] = (Any, None)
    return create_model(graph.get_name("State"), **fields).model_json_schema()


def graph_schemas(graph: Pregel) -> dict:
    builders = {
        "input_schema": graph.get_input_jsonschema,
        "output_schema": graph.get_output_jsonschema,
        "state_schema": lambda: _state_schema(graph),
        "config_schema": lambda: _config_schema(graph),
        "context_schema": graph.get_context_jsonschema,
    }
    out = {}
    for key, build in builders.items():
        try:
            out[key] = build()
        except Exception as exc:  # noqa: BLE001 - a schema we can't build is reported as null
            logger.warning("Could not build %s for graph %s: %s", key, graph.name, exc)
            out[key] = None
    return out
