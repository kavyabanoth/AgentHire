"""
Grounding Verifier
--------------------
Responsibility: after an LLM agent writes text (tailored resume, cover letter),
check that every tool / technology it mentions is actually supported by the
candidate's real resume (+ retrieved Career Vault context).

Why this exists: prompts that say "never invent experience" reduce, but do not
eliminate, hallucinated claims. In a real run the cover letter claimed Postman
usage that was nowhere in the resume. This module is a deterministic safety
net that runs AFTER generation, so the pipeline can retry or warn instead of
silently shipping a false claim.

How it works:
  1. Build a vocabulary of "claimable" terms: a curated list of common tools
     plus the skills named in the job description.
  2. Find which of those terms appear in the generated text.
  3. A term is UNSUPPORTED if it appears in the output but not in the source
     text (the real resume + retrieved context).
  4. For cover letters, a sentence that only expresses learning intent
     ("I look forward to learning Jira") is allowed -- that is honest, not a
     claim of experience.
"""

import json
import re

# Tools / technologies that LLMs commonly add to resumes. Extend freely.
TOOL_VOCAB = [
    "Postman", "Jira", "Rest Assured", "Selenium", "Cypress", "Playwright",
    "JUnit", "TestNG", "Jenkins", "Docker", "Kubernetes", "AWS", "Azure", "GCP",
    "Terraform", "Kafka", "Redis", "GraphQL", "Tableau", "Power BI", "Snowflake",
    "Spark", "Hadoop", "Airflow", "TensorFlow", "PyTorch", "Scikit-learn",
    "Pandas", "NumPy", "Spring Boot", "Django", "Flask", "Angular", "Vue",
    "TypeScript", "JavaScript", "Java", "C++", "Go", "Rust", "PHP", "Laravel",
    "MySQL", "PostgreSQL", "MongoDB", "SQL", "Node.js", "Express", "React",
    "FastAPI", "LangChain", "LangGraph", "ChromaDB", "Git", "GitHub Actions",
    "Linux", "Claude Code", "Swagger", "Confluence", "Figma", "Salesforce",
    "HubSpot", "Zendesk", "WhatsApp", "Webhooks", "CRM", "CI/CD", "Nmap",
    "Wireshark", "Kali Linux", "Burp Suite", "Metasploit", "Streamlit",
]

# Words that mean "I want to learn this", not "I have done this".
LEARNING_INTENT = re.compile(
    r"\b(learn|learning|eager|excited|look(?:ing)? forward|keen|interested|"
    r"aim to|hope to|master|mastering|grow|gain|explore|familiari[sz]e|"
    r"ramp up|pick up|get up to speed|build on|expand)\b",
    re.IGNORECASE,
)

# JD skills that are soft/generic and not tool claims.
_SOFT_SKILL = re.compile(
    r"(communicat|problem|solving|mindset|ownership|team|leadership|learning|"
    r"adapt|collaborat|action|fast|ship|customer|generalist|experience|"
    r"familiarity|internship|support|quality|testing|development)",
    re.IGNORECASE,
)

# Alternate spellings so "Node.js" in the resume matches "NodeJS" in the output.
ALIASES = {
    "node.js": ["nodejs", "node js"],
    "power bi": ["powerbi"],
    "postgresql": ["postgres"],
    "ci/cd": ["cicd"],
    "kali linux": ["kali"],
}


def flatten_text(obj) -> str:
    """Flatten any dict/list/str into one searchable string."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, float)):
        return str(obj)
    if isinstance(obj, dict):
        return " ".join(flatten_text(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ".join(flatten_text(v) for v in obj)
    return str(obj)


# Everyday English words that are also tool names: match only with exact casing
# so "express my interest" is not mistaken for the Express framework.
CASE_SENSITIVE = {"Go", "Express", "Spark", "React", "Vue"}


def _term_pattern(term: str) -> re.Pattern:
    """Whole-term match that also works for C++, Node.js, CI/CD."""
    forms = [term] + ALIASES.get(term.lower(), [])
    alternation = "|".join(re.escape(f) for f in forms)
    flags = 0 if term in CASE_SENSITIVE else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])", flags)


def build_vocabulary(jd: dict | None = None) -> list[str]:
    """Curated tool list plus short, tool-like skills named in the JD."""
    vocab = list(TOOL_VOCAB)
    if jd:
        names = jd.get("required_skills", []) + jd.get("preferred_skills", [])
        for name in names:
            clean = re.sub(r"\s*\(.*?\)", "", str(name)).strip()
            if clean and len(clean.split()) <= 3 and not _SOFT_SKILL.search(clean):
                vocab.append(clean)
    seen, unique = set(), []
    for term in vocab:
        if term.lower() not in seen:
            seen.add(term.lower())
            unique.append(term)
    return unique


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def find_unsupported_claims(
    output_text: str,
    source_text: str,
    vocabulary: list[str],
    allow_learning_intent: bool = False,
) -> list[dict]:
    """Return [{"term": str, "sentence": str}] for every vocabulary term that the
    output mentions but the source does not support."""
    violations = []
    seen_terms = set()
    for term in vocabulary:
        pattern = _term_pattern(term)
        if pattern.search(source_text):
            continue  # genuinely in the resume -> supported
        for sentence in _sentences(output_text):
            if not pattern.search(sentence):
                continue
            if allow_learning_intent and LEARNING_INTENT.search(sentence):
                continue  # honest "I want to learn X"
            if term.lower() not in seen_terms:
                seen_terms.add(term.lower())
                violations.append({"term": term, "sentence": sentence})
            break
    return violations


def check_cover_letter(letter: str, resume: dict, retrieved_context: str, jd: dict) -> dict:
    source = flatten_text(resume) + " " + (retrieved_context or "")
    violations = find_unsupported_claims(
        letter, source, build_vocabulary(jd), allow_learning_intent=True
    )
    return {"passed": not violations, "violations": violations}


def check_tailored_resume(tailored: dict, resume: dict, jd: dict) -> dict:
    """Tailored resume may reorder/rephrase, but must not add new tools."""
    source = flatten_text(resume)
    # Ignore the agent's own explanation of what it changed.
    output = flatten_text({k: v for k, v in tailored.items() if k != "tailoring_notes"})
    violations = find_unsupported_claims(output, source, build_vocabulary(jd))
    return {"passed": not violations, "violations": violations}


def remove_unsupported_skills(tailored: dict, resume: dict, violations: list[dict]) -> dict:
    """Last-resort cleanup: drop any skill-list entry that carries an unsupported term."""
    bad = [_term_pattern(v["term"]) for v in violations]
    skills = tailored.get("skills")
    if isinstance(skills, list) and bad:
        tailored["skills"] = [s for s in skills if not any(p.search(str(s)) for p in bad)]
    return tailored


def format_feedback(violations: list[dict]) -> str:
    """Text appended to a retry prompt telling the LLM exactly what to remove."""
    terms = ", ".join(sorted({v["term"] for v in violations}))
    return (
        "\n\nCORRECTION REQUIRED: your previous answer claimed experience with these "
        f"items, which are NOT in the candidate's resume: {terms}. Rewrite without "
        "claiming them. You may say the candidate is eager to learn them, but never "
        "that the candidate has used them. Return ONLY the JSON."
    )


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2)
