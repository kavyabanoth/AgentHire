"""End-to-end test of the retry loop with a fake LLM (no network, no API key)."""
import json

from agents import cover_letter
from tests.fixtures import JD, RESUME

BAD = {"cover_letter": "Dear Hiring Manager,\nI tested every endpoint with Postman.\nSincerely,\n[Your Name]",
       "key_points_used": ["AgentHire AI"]}
GOOD = {"cover_letter": "Dear Hiring Manager,\nI built Node.js APIs and look forward to learning Postman.\nSincerely,\n[Your Name]",
        "key_points_used": ["Banking Ledger API"]}

MATCH = {"matched_skills": [{"skill": "Python", "score": 1.0}],
         "missing_skills": [{"skill": "Postman", "score": 0.1}]}


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        return type("R", (), {"content": json.dumps(reply)})()


def _run(monkeypatch, replies, name=""):
    llm = FakeLLM(replies)
    monkeypatch.setattr(cover_letter, "ChatGroq", lambda **kw: llm)
    monkeypatch.setattr(cover_letter, "query_career_vault", lambda *a, **k: {"documents": [[]]})
    result = cover_letter.generate_cover_letter(RESUME, JD, MATCH, "superfone", "kavya", candidate_name=name)
    return result, llm


def test_unsupported_claim_triggers_one_retry_with_feedback(monkeypatch):
    result, llm = _run(monkeypatch, [BAD, GOOD], name="Kavya Banoth")
    assert len(llm.prompts) == 2
    assert "CORRECTION REQUIRED" in llm.prompts[1] and "Postman" in llm.prompts[1]
    assert result["grounding"] == {"passed": True, "retried": True, "violations": []}
    assert "tested every endpoint with Postman" not in result["cover_letter"]


def test_clean_first_draft_is_not_retried(monkeypatch):
    result, llm = _run(monkeypatch, [GOOD])
    assert len(llm.prompts) == 1
    assert result["grounding"]["retried"] is False


def test_still_bad_after_retry_is_reported_not_hidden(monkeypatch):
    result, llm = _run(monkeypatch, [BAD, BAD])
    assert len(llm.prompts) == 2  # exactly one retry, no infinite loop
    assert result["grounding"]["passed"] is False
    assert result["grounding"]["violations"][0]["term"] == "Postman"


def test_signature_placeholder_is_filled(monkeypatch):
    result, _ = _run(monkeypatch, [GOOD], name="Kavya Banoth")
    assert "[Your Name]" not in result["cover_letter"]
    assert result["cover_letter"].rstrip().endswith("Kavya Banoth")
