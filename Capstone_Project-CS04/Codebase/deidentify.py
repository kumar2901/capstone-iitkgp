"""De-identification: mask personal identifiers (PHI) in patient text before any LLM sees it.

Rule-based and offline, so it runs before anything leaves the machine. Follows the
spirit of the HIPAA Safe Harbor list: names, IDs (MRN, insurance, SSN, Aadhaar), phone,
email, street address, full dates, and ages above 89. Clinical facts (vitals, labs, drug
names, the age itself up to 89) are kept because the assistant needs them.
"""
import re
from collections import Counter

# A capitalised name of 1-4 words, e.g. "John A. Smith" or "Mary O'Neil"
_NAME = r"[A-Z][a-zA-Z'\-]+(?:[ \t]+[A-Z][a-zA-Z'\-.]*){0,3}"
_MONTH = (r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?")

# (category, pattern, replacement). Order matters: specific IDs before generic numbers/dates.
# Label-based rules keep the label ("MRN: ") and mask only the value (group "v").
_RULES: list[tuple[str, re.Pattern, str]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[ID]"),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}\b"), "[ID]"),
    ("ID", re.compile(r"(?P<label>\b(?:MRN|Medical Record(?: Number| No\.?)?|Patient ID|Hospital (?:ID|No\.?)|"
                      r"Insurance(?: ID| No\.?| Number)?|Policy(?: No\.?| Number)?|Account(?: No\.?)?)"
                      r"[ \t]*[:#]?[ \t]*)(?P<v>[A-Z0-9][A-Z0-9-]{3,})", re.IGNORECASE), "[ID]"),
    ("PHONE", re.compile(r"(?<![\w/])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])\d{3,4}[ .-]?\d{3,4}(?![\w/])"),
     "[PHONE]"),
    ("ADDRESS", re.compile(r"(?P<label>\bAddress[ \t]*:[ \t]*)(?P<v>[^\n]+)", re.IGNORECASE), "[ADDRESS]"),
    ("ADDRESS", re.compile(r"\b\d{1,5}[ \t]+(?:[A-Z][a-z]+[ \t]+){1,3}"
                           r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Boulevard|Blvd|Drive|Dr|Nagar|Marg)\b\.?"), "[ADDRESS]"),
    ("NAME", re.compile(r"(?P<label>\b(?:Patient(?: Name)?|Name|Mother|Father|Guardian|Parent|Next of Kin|"
                        r"Referred by|Referring Physician|Physician|Attending|Doctor|Consultant|Nurse)"
                        r"[ \t]*:[ \t]*(?:(?:Dr|Mr|Mrs|Ms|Miss)\.?[ \t]+)?)(?P<v>" + _NAME + ")"), "[NAME]"),
    ("NAME", re.compile(r"(?P<label>\b(?:Dr|Mr|Mrs|Ms|Miss)\.?[ \t]+)(?P<v>" + _NAME + ")"), "[NAME]"),
    # Free text typed in the chat: "my name is Jane Doe", "her son is called Tom" (case-insensitive
    # trigger words; the name itself must be capitalised so "called it" is not masked)
    ("NAME", re.compile(r"(?P<label>(?i:\b(?:my|his|her|their|the patient'?s|patient'?s)[ \t]+name[ \t]+is|"
                        r"\b(?:called|named))[ \t]+)(?P<v>" + _NAME + ")"), "[NAME]"),
    ("DATE", re.compile(r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|"
                        r"\d{1,2}[ \t]+" + _MONTH + r",?[ \t]+\d{4}|" + _MONTH + r"[ \t]+\d{1,2},?[ \t]+\d{4})\b"),
     "[DATE]"),
]
# Ages above 89 are identifying (Safe Harbor): "93-year-old" -> "90+-year-old"
_OLD_AGE = re.compile(r"\b(?P<age>9\d|1[0-2]\d)(?P<rest>[- ](?:years?|yrs?|y)[- ]?old)\b", re.IGNORECASE)


def _replace(rule_text: str, pattern: re.Pattern, replacement: str) -> tuple[str, int]:
    """Apply one rule; label-based rules keep the label group and replace only the value."""
    if "v" in pattern.groupindex:
        return pattern.subn(lambda m: (m.group("label") or "") + replacement, rule_text)
    return pattern.subn(replacement, rule_text)


def deidentify(text: str) -> tuple[str, Counter]:
    """Return (masked text, Counter of masked items per category). Originals are never logged."""
    counts: Counter = Counter()
    for category, pattern, replacement in _RULES:
        text, n = _replace(text, pattern, replacement)
        if n:
            counts[category] += n
    text, n = _OLD_AGE.subn(lambda m: "90+" + m.group("rest"), text)
    if n:
        counts["AGE>89"] += n
    return text, counts


def audit_line(counts: Counter) -> str:
    """One-line, PHI-free summary of what was masked, e.g. 'masked 1 NAME, 2 DATE'."""
    if not counts:
        return "no identifiers found"
    return "masked " + ", ".join(f"{n} {category}" for category, n in sorted(counts.items()))
