"""Text stage: summarise patient notes / prescriptions into structured medical facts (text LLM)."""
import logging
from langchain_core.output_parsers import StrOutputParser
from prompts import EXTRACT_MEDICAL_PROMPT

log = logging.getLogger(__name__)

def process_patient_text(llm, text: str) -> str:
    """Extract and summarize medical information from patient notes."""
    chain = EXTRACT_MEDICAL_PROMPT | llm | StrOutputParser()
    summary = chain.invoke({"text": text})
    log.info("Extracted medical info (%d chars)", len(summary))
    return summary.strip()
