"""Reload skills on every run, so a thread sees skills added, edited or deleted since it began.

SkillsMiddleware loads skills once per thread and keeps them in `skills_metadata`. Clearing
it after each run makes the next run load every source again (the docs' "Reload skills").
A reload that finds the same skills produces the same prompt, so the prompt cache holds.
"""

from typing import Any

from deepagents.middleware import SkillsState
from langchain.agents.middleware import AgentMiddleware


class ReloadSkillsMiddleware(AgentMiddleware[SkillsState]):
    state_schema = SkillsState

    # after_agent, not after_model: a reset mid-run would leave the run's remaining model
    # calls with no skills listed. `None`, not `[]`: an empty list means "no skills".
    def after_agent(self, state: SkillsState, runtime) -> dict[str, Any] | None:
        return {"skills_metadata": None}
