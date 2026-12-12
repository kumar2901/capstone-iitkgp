"""Extract structured candidate data from CV text (LLM 1 stage)."""
from config import MAX_INPUT_CHARS
from llm_utils import structured_call
from prompts import EXTRACT_CV_PROMPT
from schemas import CandidateData


def extract_candidate(llm, text: str, retries: int = 3) -> CandidateData:
    """CV text -> CandidateData. Text beyond MAX_INPUT_CHARS is truncated to fit the model context."""
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
    return structured_call(llm, EXTRACT_CV_PROMPT, CandidateData, {"text": text}, retries)
