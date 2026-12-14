"""Text stage: extract structured medical entities from (de-identified) patient notes.

1) The text LLM fills the MedicalEntities schema (JSON), retried with the parse error as a hint.
2) Code normalises the result: drug names lower-case, dosing abbreviations spelled out
   (BID -> twice daily, Q6H -> every 6 hours), sex/allergy wording unified (an 'Allergies:'
   line the model skipped is filled in by rule), and the vital
   signs replaced by the values parsed with fixed rules (the same numbers triage uses), so
   the LLM can never change a heart rate or SpO2. Lab flags (high/low/...) are kept only when
   the notes write them on that test's line.
3) render() turns the entities into a compact block for the conversation context.
"""
import logging
import re

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser

from prompts import EXTRACT_ENTITIES_PROMPT
from schemas import MedicalEntities
from triage import Vitals, parse_vitals

log = logging.getLogger(__name__)

# Dosing abbreviations -> plain words (matched as whole words, case-insensitive)
FREQUENCY_WORDS = {
    r"\bq\.?d\.?\b|\bo\.?d\.?\b|^daily$": "once daily",   # bare 'daily' only (not 'twice daily')
    r"\bb\.?i\.?d\.?\b": "twice daily",
    r"\bt\.?i\.?d\.?\b": "three times daily",
    r"\bq\.?i\.?d\.?\b": "four times daily",
    r"\bq\.?h\.?s\.?\b": "at bedtime",
    r"\bp\.?r\.?n\.?\b": "as needed",
}
_EVERY_N_HOURS = re.compile(r"\bq\s?(\d{1,2})\s?h\b", re.IGNORECASE)   # Q6H -> every 6 hours
# Lab flag words must appear in the notes on the test's own line, otherwise the flag is dropped
LAB_FLAG_WORDS = {"high": ("high", "elevated", "raised", "increased"), "low": ("low", "decreased", "reduced"),
                  "normal": ("normal", "within normal"), "pending": ("pending",)}
_ALLERGY_LINE = re.compile(r"(?im)^\s*allerg(?:y|ies)\s*:\s*(.+)$")
_NO_ALLERGY = re.compile(r"^(none( known)?|nkda|nka|no known (drug )?allergies)$", re.IGNORECASE)
# LLM vital-sign names that mean the same as the rule-parsed ones (removed to avoid duplicates)
_VITAL_SYNONYMS = {
    "temperature": ("temp", "temperature", "body temperature"),
    "heart rate": ("hr", "heart rate", "pulse", "pulse rate"),
    "respiratory rate": ("rr", "respiratory rate", "resp rate", "breathing rate"),
    "spo2": ("spo2", "oxygen saturation", "o2 sat", "o2 saturation", "saturation"),
    "consciousness": ("consciousness", "mental status", "avpu", "gcs"),
}


def _strip_fences(text: str) -> str:
    """Remove <think> blocks and ```json fences that some models wrap around JSON."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def normalise_frequency(text: str) -> str:
    """Spell out dosing abbreviations: 'BID' -> 'twice daily', 'Q6H' -> 'every 6 hours'."""
    text = _EVERY_N_HOURS.sub(lambda m: f"every {m.group(1)} hours", text)
    for pattern, words in FREQUENCY_WORDS.items():
        text = re.sub(pattern, words, text, flags=re.IGNORECASE)
    return text.strip()


def rule_vitals(v: Vitals) -> dict[str, str]:
    """Vital signs found by the triage rules, as display strings with units."""
    out = {}
    if v.temp_c is not None:
        out["temperature"] = f"{v.temp_c} C"
    if v.heart_rate is not None:
        out["heart rate"] = f"{v.heart_rate} bpm"
    if v.resp_rate is not None:
        out["respiratory rate"] = f"{v.resp_rate}/min"
    if v.spo2 is not None:
        out["spo2"] = f"{v.spo2}% on {'oxygen' if v.on_oxygen else 'room air'}"
    if v.alert is not None:
        out["consciousness"] = "alert" if v.alert else "new confusion / reduced"
    return out


def grounded_flag(test: str, flag: str, notes: str) -> str:
    """Return the lab flag (high/low/normal/pending) written on the test's line in the notes, or ''.
    The LLM's own flag is ignored: a live run labelled WBC 18,200/uL 'normal' with no such word
    in the notes."""
    if not test.strip():
        return ""
    for line in notes.splitlines():
        if test.lower() in line.lower():
            text = line.lower()
            for canonical, words in LAB_FLAG_WORDS.items():
                if any(re.search(rf"\b{w}\b", text) for w in words):
                    return canonical
    return ""


def normalise(entities: MedicalEntities, notes: str) -> MedicalEntities:
    """Apply the code-side normalisation rules described in the module docstring."""
    for med in entities.medications:
        med.name = med.name.strip().lower()
        raw = med.frequency.strip()
        if raw and med.dose.lower().rstrip(". ").endswith(raw.lower()):   # '10mg daily' + 'daily'
            med.dose = med.dose.rstrip(". ")[: -len(raw)].strip()
        med.frequency = normalise_frequency(raw)
    entities.medications = [m for m in entities.medications if m.name]
    sex = entities.sex.strip().lower()
    entities.sex = {"m": "male", "f": "female"}.get(sex, sex)
    for lab in entities.labs:                     # keep a flag only if the notes state it
        lab.flag = grounded_flag(lab.test, lab.flag, notes)
        if lab.unit and lab.value.lower().rstrip(". ").endswith(lab.unit.lower()):
            lab.unit = ""                         # '112 mg/dL' + 'mg/dL' -> shown once
    if not entities.allergies:                    # small models sometimes skip a plain "Allergies:" line
        line = _ALLERGY_LINE.search(notes)
        if line:
            entities.allergies = [a.strip() for a in re.split(r"[,;]", line.group(1).rstrip(".")) if a.strip()]
    if any(_NO_ALLERGY.match(a.rstrip(".")) for a in entities.allergies):
        entities.allergies = ["none known"]
    # Rule-parsed vitals are authoritative: drop the LLM's version of the same sign, then add ours
    rules = rule_vitals(parse_vitals(notes))
    for canonical, names in _VITAL_SYNONYMS.items():
        if canonical in rules:
            entities.vitals = {k: v for k, v in entities.vitals.items() if k not in names}
    entities.vitals.update(rules)
    return entities


def extract_entities(llm, notes: str, retries: int = 3) -> MedicalEntities:
    """Text LLM -> MedicalEntities (validated + normalised). Raises after `retries` failed parses."""
    parser = PydanticOutputParser(pydantic_object=MedicalEntities)
    chain = EXTRACT_ENTITIES_PROMPT | llm | StrOutputParser()
    error_hint = ""
    for attempt in range(1, retries + 1):
        raw = chain.invoke({"text": notes, "format_instructions": parser.get_format_instructions(),
                            "error_hint": error_hint})
        try:
            entities = parser.parse(_strip_fences(raw))
            log.info("Entities extracted (attempt %d): %d symptoms, %d medications, %d labs",
                     attempt, len(entities.symptoms), len(entities.medications), len(entities.labs))
            return normalise(entities, notes)
        except Exception as exc:  # invalid JSON or schema mismatch -> retry with the error as a hint
            reason = str(exc).split("Got:")[-1].strip()[:300]      # the validation error, not the echo
            log.warning("Entity JSON invalid (attempt %d/%d): %s", attempt, retries, reason[:160])
            error_hint = f"Your previous answer was invalid: {reason}. Return ONLY the JSON object."
    raise ValueError(f"entity extraction failed after {retries} attempts")


def render(entities: MedicalEntities) -> str:
    """Compact, readable block of the entities for the terminal and the LLM context."""
    meds = "; ".join(" ".join(p for p in (m.name, m.dose, m.frequency) if p) for m in entities.medications)
    labs = "; ".join(" ".join(p for p in (l.test, l.value, l.unit) if p) + (f" ({l.flag})" if l.flag else "")
                     for l in entities.labs)
    vitals = "; ".join(f"{k}: {v}" for k, v in entities.vitals.items())
    rows = [
        ("Age / sex", " / ".join(p for p in (entities.age, entities.sex) if p)),
        ("Chief complaint", entities.chief_complaint),
        ("Symptoms / exam", ", ".join(entities.symptoms)),
        ("History / conditions", ", ".join(entities.conditions)),
        ("Medications", meds),
        ("Allergies", ", ".join(entities.allergies)),
        ("Vitals", vitals),
        ("Labs", labs),
        ("Imaging in notes", ", ".join(entities.imaging)),
        ("Assessment", entities.assessment),
        ("Plan", entities.plan),
    ]
    return "\n".join(f"- {name}: {value or 'not provided'}" for name, value in rows)
