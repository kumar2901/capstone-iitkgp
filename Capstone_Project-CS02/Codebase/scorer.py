
import re

from schemas import CandidateData,JobRequirements,MatchResult
from llm_utils import structured_call
from prompts import SCORE_PROMPT
from extractor import extract_candidate

# scorer.py
LLM_WEIGHT = 0.7  # make this a constant or CLI flag

def score_candidate_llm(llm, candidate: CandidateData, jd: JobRequirements,
                        retries: int = 3) -> MatchResult:
    """Llama stage: score ONE candidate against the JD requirements."""
    # Build a readable requirements list for the prompt
    req_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(jd.requirements))
    result = structured_call(llm, SCORE_PROMPT, MatchResult,
                             {"candidate": candidate.model_dump_json(),
                              "requirements": req_text}, retries)
    result.candidate_name = candidate.name
    return result

def keyword_score(candidate: CandidateData, jd: JobRequirements) -> tuple[float, list[str], list[str]]:
    """Deterministic score: % of JD keywords found in the candidate's text."""
    blob = " ".join([
        candidate.summary, " ".join(candidate.skills), " ".join(candidate.experience),
        " ".join(candidate.education), " ".join(candidate.certifications)
    ]).lower()
    keywords = list(dict.fromkeys(k.strip().lower() for k in jd.keywords if k.strip()))
    matched = [k for k in keywords if _word_in(blob, k)]
    missing = [k for k in keywords if k not in matched]
    pct = round(100 * len(matched) / len(keywords), 1) if keywords else 0.0
    return pct, matched, missing

def _word_in(text: str, keyword: str) -> bool:
    """True if keyword appears as a whole word/phrase in text."""
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])", text))


def score_candidate(extract_llm, score_llm, text: str, jd: JobRequirements,
                    source_file: str, retries: int = 3,
                    llm_weight: float = LLM_WEIGHT) -> MatchResult:
    """Full scoring pipeline for one candidate."""
    candidate = extract_candidate(extract_llm, text, retries)
    result = score_candidate_llm(score_llm, candidate, jd, retries)
    kw_pct, matched, missing = keyword_score(candidate, jd)
    result.source_file = source_file
    result.candidate_name = candidate.name or source_file
    result.keyword_score = kw_pct
    result.final_score = round(
        llm_weight * (result.llm_overall * 10) + (1 - llm_weight) * kw_pct, 1)
    return result

