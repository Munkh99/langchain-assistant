"""Copies the skills in this repo into the store, where the agent and the chat UI read them.

- `skills/organization/` -> `('skills',)`, for everyone. Only this seed writes there (auth.py
  refuses API writes), so the store is made to match the folder: removed skills are deleted.
- `skills/personal/` -> the anonymous user's `my-skills`, as a demo of personal skills. Those
  are the user's own and the agent may add more, so the seed only writes, never deletes.
"""

import asyncio
from pathlib import Path

from deepagents.backends.utils import create_file_data
from langchain.agents.middleware import AgentMiddleware
from langgraph.store.base import BaseStore

from langchain_assistant.namespaces import ANONYMOUS, SKILLS_NAMESPACE, USER_SKILLS, caller_identity, user_namespace

SKILLS_DIR = Path(__file__).parent / "skills"
ORGANIZATION_DIR = SKILLS_DIR / "organization"
PERSONAL_DIR = SKILLS_DIR / "personal"


def _skill_files(directory: Path) -> dict[str, str]:
    """Store key (path under the route, e.g. `/sql-query/SKILL.md`) -> file text."""
    return {
        "/" + path.relative_to(directory).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.name.startswith(".")
    }


async def seed(store: BaseStore, namespace: tuple[str, ...], directory: Path, *, prune: bool) -> None:
    files = await asyncio.to_thread(_skill_files, directory)  # disk reads off the event loop
    stored = {item.key: item.value.get("content") for item in await store.asearch(namespace, limit=10_000)}
    for key, content in files.items():
        if stored.get(key) != content:
            await store.aput(namespace, key, create_file_data(content))
    if prune:
        for key in stored.keys() - files.keys():
            await store.adelete(namespace, key)


# Namespaces seeded by this process. The folders only change with a new deploy, which is a
# new process, so once each is enough.
_seeded: set[tuple[str, ...]] = set()


class SeedSkillsMiddleware(AgentMiddleware):
    """Seeds on the first run, where the store is first reachable. Custom middleware runs
    ahead of SkillsMiddleware, so that run already sees the skills."""

    async def abefore_agent(self, state, runtime) -> None:
        if runtime.store is None:
            return
        targets = [(SKILLS_NAMESPACE, ORGANIZATION_DIR, True)]
        if caller_identity(runtime) == ANONYMOUS:
            targets.append((user_namespace(USER_SKILLS)(runtime), PERSONAL_DIR, False))
        for namespace, directory, prune in targets:
            if namespace not in _seeded:
                await seed(runtime.store, namespace, directory, prune=prune)
                _seeded.add(namespace)
