"""Convert LangGraph StateSnapshots into the Agent Server ThreadState schema."""

from typing import Any

from langgraph.types import StateSnapshot


def _checkpoint(config: dict | None) -> dict | None:
    configurable = (config or {}).get("configurable") or {}
    if not configurable.get("thread_id") or not configurable.get("checkpoint_id"):
        return None
    return {
        "thread_id": configurable["thread_id"],
        "checkpoint_ns": configurable.get("checkpoint_ns") or "",
        "checkpoint_id": configurable["checkpoint_id"],
        **({"checkpoint_map": configurable["checkpoint_map"]} if "checkpoint_map" in configurable else {}),
    }


def _interrupt(interrupt: Any) -> dict:
    if isinstance(interrupt, dict):
        return {"id": interrupt.get("id"), "value": interrupt.get("value")}
    return {"id": getattr(interrupt, "id", None), "value": interrupt.value}


def snapshot_to_thread_state(state: StateSnapshot) -> dict:
    return {
        "values": state.values,
        "next": list(state.next),
        "tasks": [
            {
                "id": task.id,
                "name": task.name,
                "path": task.path,
                "error": task.error,
                "interrupts": [_interrupt(i) for i in task.interrupts],
                "checkpoint": task.state["configurable"]
                if task.state is not None and not isinstance(task.state, StateSnapshot)
                else None,
                "state": snapshot_to_thread_state(task.state)
                if isinstance(task.state, StateSnapshot)
                else None,
                "result": getattr(task, "result", None),
            }
            for task in state.tasks
        ],
        "metadata": state.metadata,
        "created_at": state.created_at,
        "checkpoint": _checkpoint(state.config),
        "parent_checkpoint": _checkpoint(state.parent_config),
        "interrupts": [_interrupt(i) for i in getattr(state, "interrupts", ())],
        # Deprecated fields, still read by older SDKs.
        "checkpoint_id": (state.config or {}).get("configurable", {}).get("checkpoint_id"),
        "parent_checkpoint_id": (state.parent_config or {}).get("configurable", {}).get("checkpoint_id"),
    }


def thread_interrupts(state: StateSnapshot) -> dict[str, list[dict]]:
    """Pending interrupts keyed by task id, as stored on the Thread resource."""
    return {
        task.id: [_interrupt(i) for i in task.interrupts] for task in state.tasks if task.interrupts
    }
