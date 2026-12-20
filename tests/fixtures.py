"""Shared sample data: a resume that deliberately does NOT mention Postman, Jira,
Rest Assured or Selenium -- the exact situation where the pipeline hallucinated."""

RESUME = {
    "summary": "B.Tech student in Industrial IoT building AI agents and backend APIs.",
    "experience": [
        {
            "title": "Cybersecurity Intern",
            "company": "CDAC-MEITY",
            "duration": "Jun-Jul 2025",
            "bullets": [
                "Performed vulnerability assessment using Kali Linux, Nmap and Wireshark.",
                "Documented findings with prioritised fixes.",
            ],
        }
    ],
    "projects": [
        {
            "title": "AgentHire AI",
            "description": "Multi-agent job application platform.",
            "tech": ["LangGraph", "ChromaDB", "Streamlit", "Python"],
        },
        {
            "title": "Banking Ledger API",
            "description": "REST APIs with JWT auth.",
            "tech": ["Node.js", "Express", "MongoDB"],
        },
    ],
    "skills": ["Python", "Node.js", "REST APIs", "SQL", "Git", "Claude Code", "Linux"],
    "education": [{"degree": "B.Tech IIoT", "institution": "NIT Kurukshetra", "duration": "2023-2027"}],
    "certifications": [],
}

JD = {
    "role_title": "Engineering Intern",
    "required_skills": [
        "Python",
        "Node.js",
        "Rest Assured",
        "Postman",
        "API testing",
        "Familiarity with AI tools (e.g., Claude Code)",
    ],
    "preferred_skills": ["Jira"],
    "responsibilities": ["Ship Node.js services", "Test APIs with Postman or Rest Assured"],
    "education_required": "B.Tech or equivalent",
    "keywords": [],
}
