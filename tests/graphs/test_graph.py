"""Deterministic graph for server tests. The last message's text picks the path:

- ``SLOW``: 10 checkpointed steps of ``SLOW_STEP_SECONDS`` each (default 1.5).
- ``ASK``: ``interrupt()`` and echo the resume value.
- anything else: a streamed reply from a fake chat model.
"""

import asyncio
import itertools
import operator
import os
from typing import Annotated

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

STEP_SECONDS = float(os.getenv("SLOW_STEP_SECONDS", "1.5"))

model = GenericFakeChatModel(messages=itertools.cycle([AIMessage("PONG from the fake model")]))


class State(MessagesState):
    steps: Annotated[list[int], operator.add]


def route(state: State) -> str:
    text = state["messages"][-1].content
    return "slow" if "SLOW" in text else "ask" if "ASK" in text else "llm"


async def llm(state: State):
    return {"messages": [await model.ainvoke(state["messages"])]}


async def slow(state: State):
    await asyncio.sleep(STEP_SECONDS)
    return {"steps": [len(state.get("steps") or []) + 1]}


def slow_next(state: State) -> str:
    return END if len(state["steps"]) % 10 == 0 else "slow"


def ask(state: State):
    answer = interrupt({"question": "approve?"})
    return {"messages": [AIMessage(f"you answered {answer}")]}


builder = StateGraph(State)
builder.add_node(llm)
builder.add_node(slow)
builder.add_node(ask)
builder.add_conditional_edges(START, route, ["llm", "slow", "ask"])
builder.add_edge("llm", END)
builder.add_edge("ask", END)
builder.add_conditional_edges("slow", slow_next, ["slow", END])
graph = builder.compile()
