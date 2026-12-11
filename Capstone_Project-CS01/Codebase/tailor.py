"""Stage 3: tailor / polish the resume, then lock facts so nothing is invented."""
import re

from llm_utils import structured_call
from prompts import POLISH_PROMPT, TAILOR_PROMPT
from schemas import JobDescription, ResumeData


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
    return " ".join(parts).lower()


def lock_facts(original: ResumeData, rewritten: ResumeData) -> ResumeData:
    """Guard against hallucination: factual fields always come from `original`.

    - contact, education: copied from the original
    - experience: matched by company; title/company/dates restored, bullets taken from the
      rewrite; invented jobs are dropped and dropped jobs are restored
    - skills: the tailor can ADD skills that are supported by the original resume text
      (experience bullets, projects, summary) — this allows keyword synonyms like
      "caching" when the candidate uses Redis. Skills with no textual support are removed.
    """
    result = rewritten.model_copy(deep=True)
    result.contact = original.contact.model_copy(deep=True)
    result.education = [e.model_copy(deep=True) for e in original.education]

    # Experience: lock company/title/dates, allow rewritten bullets
    by_company = {_key(e.company): e for e in rewritten.experience if e.company}
    experience = []
    for orig in original.experience:
        new = by_company.get(_key(orig.company))
        experience.append(orig.model_copy(update={"bullets": new.bullets or orig.bullets}, deep=True)
                          if new else orig.model_copy(deep=True))
    result.experience = experience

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
    for s in original.skills:
        if s not in validated_skills:
            validated_skills.append(s)
    result.skills = list(dict.fromkeys(validated_skills))
    return result
