from agents.grounding import (
    build_vocabulary,
    check_cover_letter,
    check_tailored_resume,
    find_unsupported_claims,
    flatten_text,
    remove_unsupported_skills,
)
from tests.fixtures import JD, RESUME

SOURCE = flatten_text(RESUME)
VOCAB = build_vocabulary(JD)


def test_flags_tool_claimed_but_not_in_resume():
    letter = "I built the REST endpoints and exercised each call with Postman before release."
    found = find_unsupported_claims(letter, SOURCE, VOCAB, allow_learning_intent=True)
    assert [v["term"] for v in found] == ["Postman"]


def test_does_not_flag_tools_that_are_in_the_resume():
    letter = "I used Claude Code and Node.js to build APIs, tracing issues with Wireshark."
    assert find_unsupported_claims(letter, SOURCE, VOCAB, allow_learning_intent=True) == []


def test_learning_intent_is_allowed_in_cover_letters():
    letter = "I look forward to learning Jira and mastering regression testing with Postman."
    assert find_unsupported_claims(letter, SOURCE, VOCAB, allow_learning_intent=True) == []


def test_learning_intent_is_not_allowed_in_a_resume():
    text = "Skills: Python, Jira"
    found = find_unsupported_claims(text, SOURCE, VOCAB, allow_learning_intent=False)
    assert [v["term"] for v in found] == ["Jira"]


def test_everyday_words_are_not_mistaken_for_tools():
    letter = "I would like to express my interest and react quickly when things go wrong."
    assert find_unsupported_claims(letter, SOURCE, VOCAB, allow_learning_intent=True) == []


def test_jd_specific_tools_are_checked_too():
    jd = dict(JD, required_skills=JD["required_skills"] + ["Intercom"])
    letter = "I resolved customer tickets in Intercom every day."
    found = find_unsupported_claims(letter, SOURCE, build_vocabulary(jd), allow_learning_intent=True)
    assert [v["term"] for v in found] == ["Intercom"]


def test_check_cover_letter_report():
    bad = check_cover_letter("I validated everything with Postman.", RESUME, "", JD)
    good = check_cover_letter("I built APIs with Node.js and Express.", RESUME, "", JD)
    assert bad["passed"] is False and bad["violations"][0]["term"] == "Postman"
    assert good["passed"] is True


def test_retrieved_context_counts_as_support():
    letter = "I tested APIs with Postman."
    report = check_cover_letter(letter, RESUME, "Used Postman collections in a course project.", JD)
    assert report["passed"] is True


def test_tailored_resume_cannot_add_new_tools():
    tailored = dict(RESUME, skills=RESUME["skills"] + ["Postman", "Jira"],
                    tailoring_notes=["Added Postman"])  # notes are ignored on purpose
    report = check_tailored_resume(tailored, RESUME, JD)
    assert {v["term"] for v in report["violations"]} == {"Postman", "Jira"}

    cleaned = remove_unsupported_skills(tailored, RESUME, report["violations"])
    assert "Postman" not in cleaned["skills"] and "Jira" not in cleaned["skills"]
    assert "Python" in cleaned["skills"]


def test_reordering_skills_is_fine():
    tailored = dict(RESUME, skills=list(reversed(RESUME["skills"])))
    assert check_tailored_resume(tailored, RESUME, JD)["passed"] is True
