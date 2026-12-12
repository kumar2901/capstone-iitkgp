"""Scoring: LLM per-requirement score (LLM 2) + deterministic keyword score, combined into a final score."""
import re
from datetime import date

from config import MAX_INPUT_CHARS
from document_loader import normalize_text
from extractor import extract_candidate
from llm_utils import structured_call
from prompts import SCORE_PROMPT
from schemas import CandidateData, JobRequirements, MatchResult

# Default weight of the LLM score in the final score (overridable with --llm-weight).
LLM_WEIGHT = 0.7
# Inside the LLM score: weight of the per-requirement average vs the holistic llm_overall.
REQ_WEIGHT = 0.6
# Max points deducted when a candidate has far fewer years than the JD minimum.
MAX_EXPERIENCE_PENALTY = 15.0

# Equivalent terms: a JD keyword (key, lowercase) also matches if any value appears in the CV.
SYNONYMS = {
    "rest": ["restful", "rest api", "rest apis"],
    "restful apis": ["rest api", "rest apis", "restful"],
    "rest apis": ["rest api", "restful"],
    "ci/cd": ["ci cd", "ci-cd", "continuous integration", "github actions", "jenkins"],
    "kubernetes": ["k8s", "aks", "eks", "gke"],
    "nosql": ["cosmos db", "cosmosdb", "mongodb", "dynamodb", "cassandra"],
    "caching": ["redis", "memcached", "cache"],
    "event-driven": ["kafka", "event driven", "rabbitmq"],
    "microservices": ["microservice", "micro-services"],
    "spring boot": ["springboot", "spring-boot"],
    "ai/ml": ["machine learning", "ai", "ml", "llm", "llms", "generative ai"],
    "llms": ["llm", "large language model", "langchain", "rag"],
    "cloud": ["aws", "azure", "gcp"],
    "observability": ["prometheus", "grafana", "splunk", "monitoring"],
}


def _norm(text: str) -> str:
    """Case-insensitive, unicode-safe form of text (ligatures and dashes folded, lowercased)."""
    return normalize_text(text).lower()


def score_candidate_llm(llm, candidate: CandidateData, jd: JobRequirements,
                        retries: int = 3, raw_text: str = "") -> MatchResult:
    """LLM 2 stage: score ONE candidate against every JD requirement (0-10 + evidence).

    The scorer sees the ORIGINAL CV text (capped at MAX_INPUT_CHARS) plus the extracted skills,
    so a skill the extraction step dropped is still found ("Azure" in a bullet point counts).
    """
    req_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(jd.requirements))
    if raw_text:
        cand_text = (f"ORIGINAL CV TEXT:\n{raw_text[:MAX_INPUT_CHARS]}\n\n"
                     f"EXTRACTED SKILLS: {', '.join(candidate.skills)}")
    else:
        cand_text = candidate.model_dump_json()
    result = structured_call(llm, SCORE_PROMPT, MatchResult,
                             {"candidate": cand_text, "requirements": req_text}, retries)
    result.candidate_name = candidate.name
    return result


def candidate_blob(candidate: CandidateData, raw_text: str = "") -> str:
    """All candidate text in one normalised lowercase string (extracted fields + original CV text).

    Including the raw CV text means a keyword is still found even if the LLM
    left it out of the extracted skills list.
    """
    parts = [candidate.summary, *candidate.skills, *candidate.experience,
             *candidate.education, *candidate.certifications, raw_text]
    return _norm(" ".join(p for p in parts if p))


def keyword_score(candidate: CandidateData, jd: JobRequirements,
                  raw_text: str = "") -> tuple[float, list[str], list[str]]:
    """Deterministic score: % of JD keywords found (case-insensitive, synonym-aware) in the CV."""
    blob = candidate_blob(candidate, raw_text)
    keywords = list(dict.fromkeys(_norm(k) for k in jd.keywords if k.strip()))
    matched = [k for k in keywords if _keyword_in(blob, k)]
    missing = [k for k in keywords if k not in matched]
    pct = round(100 * len(matched) / len(keywords), 1) if keywords else 0.0
    return pct, matched, missing


def _word_in(text: str, phrase: str) -> bool:
    """True if phrase appears in text as a whole word/phrase (both already lowercase)."""
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text))


def _keyword_in(text: str, keyword: str) -> bool:
    """True if the keyword or one of its synonyms appears in text."""
    return _word_in(text, keyword) or any(_word_in(text, s) for s in SYNONYMS.get(keyword, []))


def llm_component(result: MatchResult) -> tuple[float, float]:
    """Blend per-requirement scores with the holistic score -> (requirement_avg 0–10, llm_score 0–100).

    Using every requirement score gives a fine-grained ranking (one overall 0–10 number
    moves in coarse 7-point steps). Falls back to llm_overall if no requirement was scored.
    """
    scores = [r.score for r in result.requirement_scores]
    if not scores:
        return 0.0, float(result.llm_overall * 10)
    req_avg = sum(scores) / len(scores)
    return round(req_avg, 2), round(10 * (REQ_WEIGHT * req_avg + (1 - REQ_WEIGHT) * result.llm_overall), 1)


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DATE = r"(?:(?P<{p}m>[A-Za-z]{{3,9}})\.?\s+)?(?P<{p}y>(?:19|20)\d\d)"
_RANGE_RE = re.compile(_DATE.format(p="s") + r"\s*(?:-|–|—|to)\s*(?:" + _DATE.format(p="e")
                       + r"|(?P<now>present|current|now|till date|today))", re.IGNORECASE)


def _month_index(month: str | None, year: str, default_month: int) -> int:
    """Convert (month name, year) to a month counter; unknown month -> default_month."""
    m = _MONTHS.get((month or "")[:3].lower(), default_month)
    return int(year) * 12 + m - 1


def years_from_experience(experience: list[str], today: date | None = None) -> float:
    """Total years of work experience computed from date ranges in the job entries.

    Handles "Jun 2024 - Present", "2019 - 2022", "Jan 2020 to Mar 2023"; overlapping jobs are
    merged so parallel roles are not double counted. Returns 0.0 if no range is found
    (the caller then falls back to the LLM's estimate).
    """
    today = today or date.today()
    now = today.year * 12 + today.month - 1
    spans = []
    for entry in experience:
        for m in _RANGE_RE.finditer(entry):
            start = _month_index(m.group("sm"), m.group("sy"), 1)
            end = now if m.group("now") else _month_index(m.group("em"), m.group("ey"), 12)
            if start <= end <= now + 1:
                spans.append((start, min(end, now)))
    total, cur_s, cur_e = 0, None, None
    for s_, e_ in sorted(spans):
        if cur_e is None or s_ > cur_e + 1:
            if cur_e is not None:
                total += cur_e - cur_s + 1
            cur_s, cur_e = s_, e_
        else:
            cur_e = max(cur_e, e_)
    if cur_e is not None:
        total += cur_e - cur_s + 1
    return round(total / 12, 1)


def experience_penalty(candidate_years: float, required_years: float) -> float:
    """Points to deduct when the candidate has fewer years than the JD asks for.

    Linear in the shortfall: 0 if requirement met, MAX_EXPERIENCE_PENALTY if 0% of it.
    No penalty when either value is unknown (0), so unclear CVs are not punished.
    """
    if required_years <= 0 or candidate_years <= 0 or candidate_years >= required_years:
        return 0.0
    shortfall = 1 - candidate_years / required_years
    return round(MAX_EXPERIENCE_PENALTY * shortfall, 1)


def score_candidate(extract_llm, score_llm, text: str, jd: JobRequirements,
                    source_file: str, retries: int = 3,
                    llm_weight: float = LLM_WEIGHT) -> MatchResult:
    """Full pipeline for one CV: extract (LLM 1) -> score (LLM 2) -> keyword match -> final score.

    final = llm_weight * llm_score + (1 - llm_weight) * keyword_score - experience_penalty
    """
    candidate = extract_candidate(extract_llm, text, retries)
    result = score_candidate_llm(score_llm, candidate, jd, retries, raw_text=text)
    kw_pct, _, _ = keyword_score(candidate, jd, text)
    result.source_file = source_file
    result.candidate_name = candidate.name or source_file
    result.keyword_score = kw_pct
    result.requirement_avg, result.llm_score = llm_component(result)
    # Years: computed from job date ranges when present (deterministic), else the LLM's estimate
    years = years_from_experience(candidate.experience) or candidate.total_years
    result.candidate_years, result.required_years = years, jd.min_years
    result.experience_penalty = experience_penalty(years, jd.min_years)
    raw = llm_weight * result.llm_score + (1 - llm_weight) * kw_pct
    result.final_score = round(max(0.0, raw - result.experience_penalty), 1)
    return result
