import pytest

from agents import match_score
from agents.match_score import _keyword_score, calculate_match_score
from tests.conftest import FakeEmbedder, _cos_sim
from tests.fixtures import JD, RESUME


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(match_score, "_get_model", lambda: FakeEmbedder())
    monkeypatch.setattr(match_score, "cos_sim", _cos_sim)


def test_partial_word_overlap_is_not_evidence():
    # Regression: 'Rest Assured' used to score 0.5 because 'rest' appears in 'REST APIs'.
    assert _keyword_score("Rest Assured", "built rest apis with node.js") == 0.0


def test_whole_phrase_and_plural_match():
    assert _keyword_score("REST API", "built rest apis") == 1.0
    assert _keyword_score("Python (pandas, numpy)", "python and sql") == 1.0


def test_listed_alternative_counts_as_evidence():
    assert _keyword_score("Data visualization (Power BI or Tableau)", "dashboards in tableau") == 0.85
    assert _keyword_score("Familiarity with AI tools (e.g., Claude Code)", "uses claude code daily") == 0.85


def test_generic_words_are_ignored():
    # 'Familiarity ... tools' should be judged on 'AI', not on 'familiarity'/'tools'
    assert _keyword_score("Familiarity with AI tools", "ai agents and llm apps") == 1.0


def test_tools_not_in_resume_are_never_matched():
    result = calculate_match_score(RESUME, JD)
    matched = {s["skill"] for s in result["matched_skills"]}
    missing = {s["skill"] for s in result["missing_skills"]}

    for tool in ("Rest Assured", "Postman", "Jira", "API testing"):
        assert tool not in matched, f"{tool} is not on the resume but was marked matched"
        assert tool in missing


def test_real_skills_are_matched():
    result = calculate_match_score(RESUME, JD)
    matched = {s["skill"] for s in result["matched_skills"]}
    assert {"Python", "Node.js", "Familiarity with AI tools"} <= matched


def test_result_shape_is_backward_compatible():
    result = calculate_match_score(RESUME, JD)
    for key in ("overall_match", "skills_score", "experience_score", "education_score",
                "matched_skills", "missing_skills", "partial_skills", "verdict"):
        assert key in result
    assert all("skill" in s and "score" in s for s in result["matched_skills"])
