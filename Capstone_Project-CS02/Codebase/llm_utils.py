"""Helpers for getting validated, schema-conforming JSON out of (possibly small) LLMs."""
import logging
import re
from typing import TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _strip_fences(raw: str) -> str:
    """Remove <think> blocks and ```json fences, then return the first balanced {...} object.

    Reasoning models (gpt-oss-20b/120b) may emit <think>...</think> before the JSON,
    and some models add prose after it, so a brace counter finds the real object end.
    """
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    raw = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    start = raw.find("{")
    if start == -1:
        return raw
    depth = 0
    for i in range(start, len(raw)):
        if raw[i] == "{":
            depth += 1
        elif raw[i] == "}":
            depth -= 1
            if depth == 0:
                return raw[start:i + 1]
    end = raw.rfind("}")  # unbalanced braces: fall back to first { .. last }
    return raw[start:end + 1] if end > start else raw


def _was_truncated(message) -> bool:
    """True if the model stopped because it hit its output-token limit.

    Groq/OpenAI report finish_reason="length", Ollama reports done_reason="length".
    Reasoning models (gpt-oss) spend hidden reasoning tokens from the same budget, so a
    long CV can leave the JSON cut off or empty. LangChain's JSON parser silently repairs
    cut-off JSON, so this must be checked explicitly or partial data would be accepted.
    """
    metadata = getattr(message, "response_metadata", None) or {}
    return "length" in (metadata.get("finish_reason"), metadata.get("done_reason"))


def structured_call(llm, prompt, schema: type[T], inputs: dict, retries: int = 3) -> T:
    """Invoke `llm` with `prompt` and return a validated `schema` object.

    The prompt must contain {format_instructions} and {error_hint}. On invalid or cut-off
    output the reason is fed back to the model and the call is retried (up to `retries`).
    """
    parser = PydanticOutputParser(pydantic_object=schema)
    chain = prompt | llm  # keep the AIMessage: its metadata tells us if the output was cut off
    error_hint = ""
    for attempt in range(1, retries + 1):
        message = chain.invoke({**inputs,
                                "format_instructions": parser.get_format_instructions(),
                                "error_hint": error_hint})
        if _was_truncated(message):
            log.warning("%s: output cut off at the token limit (attempt %d/%d)",
                        schema.__name__, attempt, retries)
            error_hint = ("Your previous answer was cut off because it was too long. "
                          "Keep every string short and return ONLY the JSON object.")
            continue
        try:
            return parser.parse(_strip_fences(StrOutputParser().invoke(message)))
        except (ValidationError, OutputParserException) as exc:
            reason = str(exc).splitlines()[0][:200]
            log.warning("%s: invalid output (attempt %d/%d): %s", schema.__name__, attempt, retries, reason)
            error_hint = f"Your previous output was invalid: {str(exc)[:300]}. Return ONLY valid JSON."
    raise RuntimeError(f"{schema.__name__}: invalid output after {retries} attempts")
