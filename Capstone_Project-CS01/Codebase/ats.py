"""Deterministic ATS check: keyword match between the resume and the job description (no LLM)."""
import re

from schemas import JobDescription, ResumeData

# Common synonyms/equivalences in tech resumes. If the JD says the key, the resume
# can match with any of the values (and vice versa).
SYNONYMS = {
    "caching": ["redis", "memcached", "cache"],
    "redis": ["caching", "cache"],
    "event-driven": ["kafka", "event driven", "event-streaming", "message queue"],
    "event‑driven": ["kafka", "event driven", "event-driven"],
    "performance tuning": ["performance optimization", "jvm tuning", "latency reduction"],
    "performance optimization": ["performance tuning", "jvm tuning"],
    "incident management": ["incident response", "production incidents", "on-call"],
    "slos": ["slo", "service level objectives"],
    "slis": ["sli", "service level indicators"],
    "high-throughput": ["high throughput", "high‑throughput"],
    "high‑throughput": ["high-throughput", "high throughput"],
    "restful apis": ["rest api", "rest apis", "restful"],
    "rest": ["restful", "rest api"],
    "nosql": ["cosmos db", "mongodb", "dynamodb", "cosmosdb"],
    "sql": ["mysql", "postgresql", "oracle", "database"],
    "cloud platforms": ["aws", "azure", "gcp", "cloud-native", "cloud native"],
    "guardrails": ["guardrail", "safety", "validation"],
    "hallucination prevention": ["hallucination", "fact-locking", "grounding"],
    "semantic search": ["rag", "retrieval", "vector search"],
    "model-routing": ["model routing", "agent routing"],
    "model‑routing": ["model-routing", "model routing"],
}


def _normalize(text: str) -> str:
    """Normalize unicode dashes, special chars for matching."""
    # Replace various unicode dashes with ASCII hyphen
    text = text.replace("‑", "-").replace("‐", "-").replace("–", "-").replace("—", "-")
    return text.lower()


def resume_text(resume: ResumeData) -> str:
    """Flatten all string values of the resume into one lowercase, normalized text blob."""
    parts: list[str] = []

    def walk(node) -> None:
        """Recursively collect strings from dicts/lists."""
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(resume.model_dump())
    return _normalize(" ".join(parts))


def _contains(text: str, keyword: str) -> bool:
    """True if `keyword` appears in `text` as a whole word/phrase."""
    kw = _normalize(keyword)
    pattern = r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"
    if re.search(pattern, text):
        return True
    # Check synonyms: if the keyword has known equivalents, check those too
    for syn in SYNONYMS.get(kw, []):
        syn_pattern = r"(?<![a-z0-9])" + re.escape(syn) + r"(?![a-z0-9])"
        if re.search(syn_pattern, text):
            return True
    return False


def ats_report(resume: ResumeData, jd: JobDescription) -> dict:
    """Score = % of JD keywords found in the resume, plus matched/missing lists and structure checks."""
    text = resume_text(resume)
    keywords = list(dict.fromkeys(_normalize(k.strip()) for k in jd.keywords if k.strip()))
    matched = [k for k in keywords if _contains(text, k)]
    missing = [k for k in keywords if k not in matched]
    score = round(100 * len(matched) / len(keywords), 1) if keywords else 0.0
    structure = {
        "email": bool(resume.contact.email), "phone": bool(resume.contact.phone),
        "experience": bool(resume.experience), "education": bool(resume.education),
        "skills": bool(resume.skills),
    }
    return {"score": score, "matched": matched, "missing": missing, "structure": structure}


def format_report(report: dict) -> str:
    """Human-readable one-block summary of an ATS report."""
    lacking = [k for k, ok in report["structure"].items() if not ok]
    return (f"ATS keyword score: {report['score']}%\n"
            f"  matched: {', '.join(report['matched']) or '-'}\n"
            f"  missing: {', '.join(report['missing']) or '-'}\n"
            f"  missing sections/fields: {', '.join(lacking) or '-'}")
