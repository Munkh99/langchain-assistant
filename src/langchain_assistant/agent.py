"""LangChain docs assistant: a deep agent backed by the LangChain docs MCP server."""

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langchain.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_assistant.namespaces import MEMORIES, SKILLS_NAMESPACE, USER_SKILLS, user_namespace
from langchain_assistant.providers import get_model_gemini
from langchain_assistant.reload_skills import ReloadSkillsMiddleware
from langchain_assistant.skills_seed import SeedSkillsMiddleware

SKILLS_ROUTE = "/skills/"
# Not under /skills/: BaseStore.search matches namespaces by prefix.
USER_SKILLS_ROUTE = "/my-skills/"

# Last source wins, so a user's own skill shadows an organization one of the same name.
# The chat UI lists both from the store and pins them by name (`pinned_skills`).
SKILLS_SOURCES = [(SKILLS_ROUTE, "Organization"), (USER_SKILLS_ROUTE, "Personal")]

SYSTEM_PROMPT = """U are a helpful assistant

Files under `/memories/` and `/my-skills/` are kept across conversations with this user; everything else lasts for this conversation only.

A message wrapped in `<skill name="..." path="...">` is a skill the user picked: it already holds that skill's full SKILL.md, so follow it directly and do not read that file again."""


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email."""
    # Demo stub: nothing is sent yet. It only runs after the user approves (interrupt_on below).
    return f"Sent email to {to}"


def _backend() -> CompositeBackend:
    # Scratch files live in the thread's state (checkpointed to Postgres); the routes below in
    # the Postgres store, so they outlive the thread. See namespaces.py for who owns which.
    return CompositeBackend(
        default=StateBackend(),
        routes={
            SKILLS_ROUTE: StoreBackend(namespace=lambda _rt: SKILLS_NAMESPACE),
            USER_SKILLS_ROUTE: StoreBackend(namespace=user_namespace(USER_SKILLS)),
            "/memories/": StoreBackend(namespace=user_namespace(MEMORIES)),
        },
    )


async def make_graph():
    """Graph factory used by `langgraph dev` (see langgraph.json)."""
    return create_deep_agent(
        model=get_model_gemini(),
        tools=[send_email],
        system_prompt=SYSTEM_PROMPT,
        backend=_backend(),
        middleware=[SeedSkillsMiddleware(), ReloadSkillsMiddleware()],
        skills=SKILLS_SOURCES,
        # Organization skills come from this repo; the agent may read them, not edit them.
        permissions=[FilesystemPermission(operations=["write"], paths=[f"{SKILLS_ROUTE}**"], mode="deny")],
        # Human-in-the-loop: the run pauses on these tool calls until the user decides.
        interrupt_on={
            "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
        },
        name="langchain_assistant",
    )
