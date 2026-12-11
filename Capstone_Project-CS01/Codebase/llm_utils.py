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
    """Remove thinking tags, ```json fences, and extract the JSON object.

    Reasoning models (gpt-oss-20b/120b) emit <think>...</think> before the JSON.
    Some models also wrap JSON in markdown fences.
    """
    # Remove <think>...</think> blocks (reasoning models)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    # Remove markdown fences
    raw = re.sub(r"```(?:json)?", "", raw)
    raw = raw.strip()
    # Find the JSON object: match opening { to its closing }
    # Use a simple brace-counter to handle nested objects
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
    # If braces are unbalanced, return from first { to last }
    end = raw.rfind("}")
    return raw[start:end + 1] if end > start else raw


def structured_call(llm, prompt, schema: type[T], inputs: dict, retries: int = 3) -> T:
    """Invoke `llm` with `prompt` and return a validated `schema` object.

    The prompt must contain {format_instructions} and {error_hint}. On invalid output the
    validation error is fed back to the model and the call is retried (up to `retries`).
    """
    parser = PydanticOutputParser(pydantic_object=schema)
    chain = prompt | llm | StrOutputParser()
    error_hint = ""
    for attempt in range(1, retries + 1):
        raw = chain.invoke({**inputs,
                            "format_instructions": parser.get_format_instructions(),
                            "error_hint": error_hint})
        try:
            return parser.parse(_strip_fences(raw))
        except (ValidationError, OutputParserException) as exc:
            log.warning("%s: invalid output (attempt %d/%d)", schema.__name__, attempt, retries)
            error_hint = f"Your previous output was invalid: {str(exc)[:300]}. Return ONLY valid JSON."
    raise RuntimeError(f"{schema.__name__}: invalid output after {retries} attempts")
