"""LangChain docs assistant: a deep agent backed by the LangChain docs MCP server."""

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT, SubAgent
from langchain.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_assistant.models import DEFAULT_MODEL, ModelContext, ModelSelectionMiddleware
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

SYSTEM_PROMPT = """U are a helpful assistant. feel free to tell what llm model u r 
"""

# Human-in-the-loop: the run pauses on these tool calls until the user decides.
INTERRUPT_ON = {
    "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
}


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


def general_purpose_subagent(model_selection: ModelSelectionMiddleware) -> SubAgent:
    """deepagents' default `task` subagent with the user's model pick applied.

    deepagents doesn't pass custom middleware to the general-purpose subagent it adds itself, so
    delegated work would always run on the default model. This replaces it with the same name,
    description and prompt; tools, base model and permissions are inherited as before.
    """
    return {
        **GENERAL_PURPOSE_SUBAGENT,
        "middleware": [model_selection],
        "skills": SKILLS_SOURCES,
        "interrupt_on": INTERRUPT_ON,
    }


async def make_graph():
    """Graph factory used by `langgraph dev` (see langgraph.json)."""
    return create_deep_agent(
        # The default pick; ModelSelectionMiddleware swaps in the user's pick on every call.
        model=get_model_gemini(DEFAULT_MODEL),
        tools=[send_email],
        system_prompt=SYSTEM_PROMPT,
        backend=_backend(),
        middleware=[SeedSkillsMiddleware(), ReloadSkillsMiddleware(), ModelSelectionMiddleware()],
        subagents=[general_purpose_subagent(ModelSelectionMiddleware())],
        # {"model", "effort"} from config.configurable (see models.py).
        context_schema=ModelContext,
        skills=SKILLS_SOURCES,
        # Organization skills come from this repo; the agent may read them, not edit them.
        permissions=[FilesystemPermission(operations=["write"], paths=[f"{SKILLS_ROUTE}**"], mode="deny")],
        interrupt_on=INTERRUPT_ON,
        name="langchain_assistant",
    )
