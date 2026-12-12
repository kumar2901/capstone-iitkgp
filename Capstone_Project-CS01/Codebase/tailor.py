"""Stage 3: tailor / polish the resume, then lock facts so nothing is invented."""
import logging
import re

from llm_utils import structured_call
from prompts import POLISH_PROMPT, TAILOR_PROMPT
from schemas import JobDescription, ResumeData

log = logging.getLogger(__name__)


def _key(s: str) -> str:
    """Normalise a string for matching (lowercase alphanumerics only)."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def tailor_resume(llm, resume: ResumeData, jd: JobDescription, retries: int = 3) -> ResumeData:
    """Rewrite the resume to fit the job description (keyword-aware, no new facts)."""
    return structured_call(llm, TAILOR_PROMPT, ResumeData,
                           {"resume": resume.model_dump_json(), "job": jd.model_dump_json()}, retries)


def polish_resume(llm, resume: ResumeData, retries: int = 3) -> ResumeData:
    """Polish wording and write a summary when no job description is supplied."""
    return structured_call(llm, POLISH_PROMPT, ResumeData, {"resume": resume.model_dump_json()}, retries)


def _build_full_text(resume: ResumeData) -> str:
    """Build a lowercase text blob from ALL resume fields (not just skills list)."""
    parts = [resume.summary]
    for e in resume.experience:
        parts += [e.title, e.company, *e.bullets]
    for e in resume.education:
        parts += [e.degree, e.institution, e.details]
    parts += resume.skills
    for p in resume.projects:
        parts += [p.name, p.description, *p.tech]
    parts += resume.achievements
    return " ".join(p for p in parts if p).lower()


def _numbers(text: str) -> set[str]:
    """All numbers in text, normalised ('2,000' -> '2000', '15.0' -> '15'), e.g. {'42', '2000'}."""
    found = re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in found}


def _supported(text: str, allowed: set[str]) -> bool:
    """True if every number in `text` also appears in the original resume (no invented metrics)."""
    return _numbers(text) <= allowed


def _match_jobs(original: ResumeData, rewritten: ResumeData) -> list:
    """Pair each original job with its rewritten version (or None).

    Matches on company + title first, then on company alone, and uses each rewritten
    job at most once, so two roles at the same company stay separate.
    """
    pool = list(rewritten.experience)

    def take(pred):
        for i, job in enumerate(pool):
            if pred(job):
                return pool.pop(i)
        return None

    pairs = []
    for orig in original.experience:
        new = take(lambda j: _key(j.company) == _key(orig.company) and _key(j.title) == _key(orig.title))
        if new is None:
            new = take(lambda j: _key(j.company) == _key(orig.company))
        pairs.append((orig, new))
    return pairs


def lock_facts(original: ResumeData, rewritten: ResumeData) -> ResumeData:
    """Guard against hallucination: factual fields always come from `original`.

    - contact, education, achievements (awards): copied from the original
    - experience: matched by company + title; title/company/dates restored. Rewritten
      bullets are kept only if every number in them exists in the original resume
      (e.g. an invented "cut costs by 40%" is dropped). Invented jobs are dropped,
      missing jobs restored.
    - projects: names/tech locked; rewritten description kept only if its numbers are supported
    - summary: sentences containing unsupported numbers are removed
    - skills: the tailor can ADD skills supported by the original resume text
      (e.g. "caching" when the candidate uses Redis). Unsupported skills are removed.
    """
    result = rewritten.model_copy(deep=True)
    result.contact = original.contact.model_copy(deep=True)
    result.education = [e.model_copy(deep=True) for e in original.education]
    result.achievements = list(original.achievements)

    # Every number that legitimately appears anywhere in the original resume (incl. dates)
    date_text = " ".join(f"{e.start} {e.end}" for e in original.experience)
    date_text += " " + " ".join(e.year for e in original.education)
    allowed = _numbers(_build_full_text(original) + " " + date_text)
    rejected = 0

    # Experience: lock company/title/dates, keep only rewritten bullets with supported numbers
    experience = []
    for orig, new in _match_jobs(original, rewritten):
        bullets = [b for b in (new.bullets if new else []) if _supported(b, allowed)]
        rejected += len(new.bullets) - len(bullets) if new else 0
        experience.append(orig.model_copy(update={"bullets": bullets or orig.bullets}, deep=True))
    result.experience = experience

    # Projects: lock names/tech, keep rewritten description only if its numbers are supported
    new_projects = {_key(p.name): p for p in rewritten.projects if p.name}
    projects = []
    for orig in original.projects:
        new = new_projects.get(_key(orig.name))
        desc = new.description if new and new.description and _supported(new.description, allowed) else orig.description
        rejected += bool(new and new.description and desc is orig.description and new.description != orig.description)
        projects.append(orig.model_copy(update={"description": desc}, deep=True))
    result.projects = projects

    # Summary: drop sentences with invented numbers; fall back to the original summary
    sentences = re.split(r"(?<=[.!?])\s+", rewritten.summary.strip())
    kept = [s for s in sentences if s and _supported(s, allowed)]
    rejected += len([s for s in sentences if s]) - len(kept)
    result.summary = " ".join(kept) or original.summary

    if rejected:
        log.info("fact-lock: removed %d rewritten item(s) containing numbers not in the original", rejected)

    # Skills: allow any skill that appears in the original resume's full text
    # (not just the original skills list). This lets the tailor surface implicit skills
    # like "caching" from "Redis caching layer" or "event-driven" from "Kafka event-driven pipeline".
    full_text = _build_full_text(original)
    original_keys = {_key(s) for s in original.skills}
    validated_skills = []
    for skill in rewritten.skills:
        k = _key(skill)
        # Keep if it was in original skills OR if the keyword appears in the resume text
        if k in original_keys or (len(k) >= 3 and k in full_text.replace(" ", "")):
            validated_skills.append(skill)
        elif len(skill) >= 3 and skill.lower() in full_text:
            validated_skills.append(skill)
    # Add back any original skills the tailor dropped
    validated_skills += original.skills
    # De-duplicate case-insensitively ("Java", "java", "JAVA" -> keep the first spelling)
    seen: set[str] = set()
    result.skills = []
    for skill in validated_skills:
        k = _key(skill)
        if k and k not in seen:
            seen.add(k)
            result.skills.append(skill)
    return result
