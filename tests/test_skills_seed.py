from langgraph.store.memory import InMemoryStore

from langchain_assistant.skills_seed import seed

NAMESPACE = ("skills",)


async def _store_with_old_skill():
    store = InMemoryStore()
    await store.aput(NAMESPACE, "/gone/SKILL.md", {"content": "old", "encoding": "utf-8"})
    return store


def _folder(tmp_path):
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "SKILL.md").write_text("---\nname: alpha\ndescription: A.\n---\n")
    return tmp_path


async def test_organization_seed_mirrors_the_folder(tmp_path):
    store = await _store_with_old_skill()

    await seed(store, NAMESPACE, _folder(tmp_path), prune=True)

    items = {item.key: item.value for item in await store.asearch(NAMESPACE)}
    assert list(items) == ["/alpha/SKILL.md"]
    assert items["/alpha/SKILL.md"]["content"].startswith("---\nname: alpha")
    assert items["/alpha/SKILL.md"]["encoding"] == "utf-8"


async def test_personal_seed_keeps_skills_the_user_added(tmp_path):
    store = await _store_with_old_skill()

    await seed(store, NAMESPACE, _folder(tmp_path), prune=False)

    assert sorted(item.key for item in await store.asearch(NAMESPACE)) == ["/alpha/SKILL.md", "/gone/SKILL.md"]
