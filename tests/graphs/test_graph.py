"""Deterministic graph for server tests. The last message's text picks the path:

- ``SLOW``: 10 checkpointed steps of ``SLOW_STEP_SECONDS`` each (default 1.5).
- ``ASK``: ``interrupt()`` and echo the resume value.
- ``WHO``: reply with the custom-auth identity the server passed in.
- ``BLOCK``: block the event loop with sync code for ``BLOCK_SECONDS`` (default 2.5).
- anything else: a streamed reply from a fake chat model.
"""

import asyncio
import itertools
import operator
import os
import time
from typing import Annotated

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

STEP_SECONDS = float(os.getenv("SLOW_STEP_SECONDS", "1.5"))
BLOCK_SECONDS = float(os.getenv("BLOCK_SECONDS", "2.5"))

# A fresh message per call: add_messages gives a message an id, and a reused object would
# replace the earlier reply instead of being appended.
model = GenericFakeChatModel(messages=(AIMessage("PONG from the fake model") for _ in itertools.count()))


class State(MessagesState):
    steps: Annotated[list[int], operator.add]


def route(state: State) -> str:
    text = state["messages"][-1].content
    if "BLOCK" in text:
        return "block"
    return "slow" if "SLOW" in text else "ask" if "ASK" in text else "who" if "WHO" in text else "llm"


async def llm(state: State):
    return {"messages": [await model.ainvoke(state["messages"])]}


async def slow(state: State):
    await asyncio.sleep(STEP_SECONDS)
    return {"steps": [len(state.get("steps") or []) + 1]}


def slow_next(state: State) -> str:
    return END if len(state["steps"]) % 10 == 0 else "slow"


async def block(state: State):
    time.sleep(BLOCK_SECONDS)  # sync call in an async node: nothing else on the loop runs
    return {"messages": [AIMessage("unblocked")]}


def ask(state: State):
    answer = interrupt({"question": "approve?"})
    return {"messages": [AIMessage(f"you answered {answer}")]}


def who(state: State, config: RunnableConfig):
    configurable = config["configurable"]
    user = configurable.get("langgraph_auth_user")
    return {
        "messages": [
            AIMessage(
                f"you are {configurable.get('langgraph_auth_user_id')}"
                f" ({user.identity if user else None}, {user['team'] if user else None},"
                f" {configurable.get('langgraph_auth_permissions')})"
            )
        ]
    }


builder = StateGraph(State)
builder.add_node(llm)
builder.add_node(slow)
builder.add_node(ask)
builder.add_node(who)
builder.add_node(block)
builder.add_conditional_edges(START, route, ["llm", "slow", "ask", "who", "block"])
builder.add_edge("llm", END)
builder.add_edge("ask", END)
builder.add_edge("who", END)
builder.add_edge("block", END)
builder.add_conditional_edges("slow", slow_next, ["slow", END])
graph = builder.compile()
