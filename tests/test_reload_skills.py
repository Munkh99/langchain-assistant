from langchain_assistant.reload_skills import ReloadSkillsMiddleware


def test_clears_skills_after_each_run_so_the_next_run_reloads():
    state = {"messages": [], "skills_metadata": [{"name": "sql-query"}]}
    assert ReloadSkillsMiddleware().after_agent(state, runtime=None) == {"skills_metadata": None}
