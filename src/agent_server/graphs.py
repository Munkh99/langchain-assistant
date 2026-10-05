"""Load the graphs declared in langgraph.json and bind server-managed persistence."""

import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.pregel import Pregel


def import_export(spec: str, base_dir: Path, module_name: str, what: str) -> Any:
    """Import ``./path/file.py:attr`` (relative to langgraph.json) or ``package.module:attr``."""
    path_str, _, attr = spec.rpartition(":")
    if not path_str or not attr:
        raise ValueError(f"{what} must look like './path/file.py:attr', got {spec!r}")
    if path_str.endswith(".py") or "/" in path_str:
        path = (base_dir / path_str).resolve()
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Cannot import {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    else:
        if str(base_dir) not in sys.path:
            sys.path.insert(0, str(base_dir))
        module = importlib.import_module(path_str)
    return getattr(module, attr)


class GraphRegistry:
    def __init__(self, specs: dict[str, str], base_dir: Path, checkpointer, store):
        self._specs = specs
        self._base_dir = base_dir
        self._checkpointer = checkpointer
        self._store = store
        self._exports: dict[str, Any] = {}
        self._compiled: dict[str, Pregel] = {}

    @property
    def checkpointer(self):
        return self._checkpointer

    @property
    def store(self):
        return self._store

    @property
    def graph_ids(self) -> list[str]:
        return list(self._specs)

    def load_all(self) -> None:
        if str(self._base_dir) not in sys.path:
            sys.path.insert(0, str(self._base_dir))
        for graph_id, spec in self._specs.items():
            self._exports[graph_id] = self._import(graph_id, spec)

    def _import(self, graph_id: str, spec: str) -> Any:
        return import_export(spec, self._base_dir, f"agent_server_graph_{graph_id}", f"Graph '{graph_id}'")

    def _bind(self, graph: Any) -> Pregel:
        if not isinstance(graph, Pregel):
            raise TypeError(f"Expected a compiled LangGraph graph, got {type(graph).__name__}")
        # The server owns persistence, exactly like the hosted Agent Server.
        return graph.copy(update={"checkpointer": self._checkpointer, "store": self._store})

    async def get(self, graph_id: str, config: RunnableConfig | None = None) -> Pregel:
        if graph_id not in self._exports:
            raise KeyError(graph_id)
        if graph_id in self._compiled:
            return self._compiled[graph_id]

        export = self._exports[graph_id]
        if isinstance(export, Pregel):
            self._compiled[graph_id] = self._bind(export)
            return self._compiled[graph_id]

        # Factory: called for every run so it can customise the graph per config.
        params = inspect.signature(export).parameters
        result = export(config or {}) if params else export()
        if inspect.isawaitable(result):
            result = await result
        return self._bind(result)
