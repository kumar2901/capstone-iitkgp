"""Stage 1 (Gemma): unstructured profile text -> structured ResumeData."""
import logging

from config import MAX_INPUT_CHARS
from llm_utils import structured_call
from prompts import EXTRACT_PROMPT
from schemas import ResumeData

log = logging.getLogger(__name__)


def extract_resume(llm, text: str, retries: int = 3) -> ResumeData:
    """Extract resume fields from raw text; long input is truncated for small-context models."""
    if len(text) > MAX_INPUT_CHARS:
        log.warning("Input truncated from %d to %d characters", len(text), MAX_INPUT_CHARS)
        text = text[:MAX_INPUT_CHARS]
    return structured_call(llm, EXTRACT_PROMPT, ResumeData, {"text": text}, retries)
