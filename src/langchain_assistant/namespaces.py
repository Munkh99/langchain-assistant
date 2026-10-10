"""Store namespaces shared by the agent's file routes and the store auth (auth.py).

| Namespace                           | Holds                           | Written by           |
| ----------------------------------- | ------------------------------- | -------------------- |
| `('skills',)`                       | organization skills, from repo  | the seed only        |
| `(assistant, 'my-skills', user)`    | one user's own skills           | that user, the agent |
| `(assistant, 'memories', user)`     | one user's notes                | the agent            |

Clients read skills with the server's own store API (`POST /store/items/search`), so
listing them needs no custom endpoint.
"""

ANONYMOUS = "anonymous"

SKILLS_NAMESPACE = ("skills",)
USER_SKILLS = "my-skills"
MEMORIES = "memories"
# Second element of a per-user namespace; the third is always the caller's identity.
PER_USER = (USER_SKILLS, MEMORIES)


def _assistant(runtime) -> str:
    server = getattr(runtime, "server_info", None)
    return getattr(server, "assistant_id", None) or ANONYMOUS


def caller_identity(runtime) -> str:
    """The authenticated caller, or one shared sentinel when the server runs without auth."""
    server = getattr(runtime, "server_info", None)
    user = getattr(server, "user", None)
    return getattr(user, "identity", None) or ANONYMOUS


def user_namespace(kind: str):
    """Namespace factory for a StoreBackend route owned by one caller of one assistant."""
    return lambda runtime: (_assistant(runtime), kind, caller_identity(runtime))
