from schemas import CandidateData
from llm_utils import structured_call
from config import MAX_INPUT_CHARS
from prompts import EXTRACT_CV_PROMPT


def extract_candidate(llm, text: str, retries: int = 3) -> CandidateData:
    """Gemma stage: CV text → CandidateData."""
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
    return structured_call(llm, EXTRACT_CV_PROMPT, CandidateData, {"text": text}, retries)
