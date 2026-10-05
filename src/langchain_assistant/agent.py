"""LangChain docs assistant: a deep agent backed by the LangChain docs MCP server."""

import asyncio
import os
import warnings

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_nvidia_ai_endpoints import ChatNVIDIA

# Newer NIM models aren't in the client's model registry yet but work fine.
warnings.filterwarnings("ignore", message=".*type is unknown and inference may fail")

MCP_SERVERS = {
    "langchain_docs": {
        "transport": "streamable_http",
        "url": "https://docs.langchain.com/mcp",
    },
}

SYSTEM_PROMPT = """You are an expert assistant for LangChain, LangGraph, LangSmith and Deep Agents.

Always ground your answers in the official documentation:
- Use `search_docs_by_lang_chain` to find relevant pages and code examples.
- Use `query_docs_filesystem_docs_by_lang_chain` to read full pages or grep across the docs when search snippets are not enough.
- For multi-part questions, plan with `write_todos` and delegate focused research to subagents.

Answer with working, up-to-date code examples and cite the documentation URLs you used.
If the docs do not cover something, say so instead of guessing.

Files under `/memories/` are kept across conversations with this user; everything else lasts for this conversation only."""


_tools = None
_model = None


async def _get_tools():
    """Load MCP tools once and reuse them across graph builds."""
    global _tools
    if _tools is None:
        _tools = await MultiServerMCPClient(MCP_SERVERS).get_tools()
    return _tools


async def _get_model():
    """Create the NIM chat model once; its constructor makes a blocking HTTP call."""
    global _model
    if _model is None:
        # model_name = os.getenv("NVIDIA_MODEL", "deepseek-ai/deepseek-v4.1-flash")
        model_name = os.getenv("NVIDIA_MODEL", "meta/muse-glimmer-30b")
        # output_version="v1" puts reasoning into message.content as a
        # {"type": "reasoning"} block so Studio / chat UIs can render it;
        # otherwise it only lives in additional_kwargs["reasoning_content"].
        # The client defaults to 1024 output tokens, and reasoning counts toward them:
        # long thinking (especially in Mongolian, ~several tokens per word) got cut off mid-way.
        max_tokens = int(os.getenv("NVIDIA_MAX_TOKENS", "16384"))
        _model = await asyncio.to_thread(
            ChatNVIDIA, model=model_name, max_tokens=max_tokens, output_version="v1"
        )
    return _model


def _memories_namespace(runtime) -> tuple[str, ...]:
    """One store namespace per authenticated user; shared when the server runs without auth."""
    user = runtime.server_info.user if runtime.server_info else None
    return (user.identity if user else "anonymous", "memories")


def _backend() -> CompositeBackend:
    # Scratch files live in the thread's state (checkpointed to Postgres); /memories/ in the
    # Postgres store, so it outlives the thread.
    return CompositeBackend(
        default=StateBackend(),
        routes={"/memories/": StoreBackend(namespace=_memories_namespace)},
    )


async def make_graph():
    """Graph factory used by `langgraph dev` (see langgraph.json)."""
    tools = await _get_tools()

    return create_deep_agent(
        model=await _get_model(),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        backend=_backend(),
        subagents=[
            {
                "name": "docs-researcher",
                "description": "Researches a single focused topic in the LangChain docs and returns a concise summary with code and source URLs.",
                "system_prompt": "You research one topic in the LangChain documentation. Search, read the relevant pages, and return a concise summary with code snippets and source URLs.",
                "tools": tools,
            }
        ],
        name="langchain_assistant",
    )
