"""Rule-based triage: an urgency level computed from the patient notes and the user's questions.

The level comes from fixed, published rules (not from the LLM), so it is reproducible and
can be checked by hand. The LLM only explains it.
  - Adults (16+): NEWS2 (Royal College of Physicians, 2017). Total 0-4 = low, any single
    parameter scoring 3 = low-medium, 5-6 = medium, 7+ = high.
  - Children (< 16): WHO IMCI pneumonia signs (fast breathing by age, chest indrawing,
    general danger signs, SpO2 < 90%), because NEWS2 is validated for adults only.
  - Both: specific danger signs written in the notes (negated mentions such as
    "No seizures" are ignored) and emergency symptoms the user types in the chat.
Educational use only: it does not replace clinical triage.
"""
import re
from dataclasses import dataclass, field

EMERGENCY, PRIORITY, ROUTINE = "EMERGENCY", "PRIORITY", "ROUTINE"
ADDED_MARKER = "Additional information (reported in chat):"   # prefix of details added with 'add'
ADVICE = {
    EMERGENCY: "seek emergency care now (call the local emergency number)",
    PRIORITY: "needs review by a clinician today",
    ROUTINE: "routine follow-up as planned",
}

# Danger signs in the notes -> level. Matched case-insensitively, skipped when negated.
CHEST_INDRAWING = r"chest indrawing|subcostal retraction|intercostal retraction"
NOTE_DANGER_SIGNS = {
    r"unconscious|unresponsive|lethargic": EMERGENCY,
    r"convulsion|seizure": EMERGENCY,
    r"cyanosis|cyanotic|blue lips": EMERGENCY,
    r"unable to drink|not able to drink|stops drinking|vomits everything": EMERGENCY,
    CHEST_INDRAWING: PRIORITY,
    r"hemianopia|one-sided weakness|hemiparesis|slurred speech|facial droop": PRIORITY,
    r"new[- ]onset visual disturbance|sudden vision loss": PRIORITY,
}
# Emergency symptoms the user may type in the chat; shown immediately (negated mentions ignored).
QUESTION_RED_FLAGS = {
    r"chest pain|crushing chest": "chest pain",
    r"can'?t breathe|cannot breathe|struggling to breathe|severe(ly)? breathless": "severe breathing difficulty",
    r"unconscious|passed out|fainted|unresponsive": "loss of consciousness",
    r"seizure|convulsion|fitting": "seizure",
    r"blue lips|turning blue|cyanos": "cyanosis",
    r"coughing (up )?blood|vomiting blood|heavy bleeding": "bleeding",
    r"slurred speech|face drooping|facial droop|weakness on one side": "possible stroke",
    r"suicid|kill myself|self[- ]harm": "risk of self-harm",
}
# A sign is "not present" if its clause negates it ("No seizures, weakness") or makes it a
# future condition ("review sooner if ... the child stops drinking").
_NOT_PRESENT = re.compile(r"\b(no|not|denies|denied|without|negative for|absence of|"
                          r"if|unless|in case|watch for|return)\b", re.IGNORECASE)
# Clause boundaries: sentence-ending period (not a decimal point), ';', ':', blank line or bullet.
# Plain newlines are NOT boundaries because clinical notes wrap lines mid-sentence.
_CLAUSE_BOUNDARY = re.compile(r"\.(?=\s)|[;:]|\n\s*\n|\n\s*-")


@dataclass
class Vitals:
    """Vital signs parsed from the notes; None = not found."""
    age_years: float | None = None
    resp_rate: int | None = None
    spo2: int | None = None
    on_oxygen: bool = False
    systolic_bp: int | None = None
    heart_rate: int | None = None
    temp_c: float | None = None
    alert: bool | None = None          # True = alert, False = new confusion / reduced consciousness


@dataclass
class TriageResult:
    """Urgency level with the method used and the reasons behind it."""
    level: str
    method: str
    reasons: list[str] = field(default_factory=list)

    def format(self) -> str:
        """Readable block for the terminal and for the LLM's context."""
        lines = [f"TRIAGE: {self.level} - {ADVICE[self.level]}", f"Method: {self.method}"]
        lines += [f"  - {r}" for r in self.reasons]
        return "\n".join(lines)


def _number(pattern: str, text: str) -> float | None:
    """First number captured by `pattern` (case-insensitive), or None."""
    m = re.search(pattern, text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def parse_vitals(text: str) -> Vitals:
    """Vital signs from the notes; details added later in the chat ('add ...', appended after
    ADDED_MARKER) override the earlier values, so a new SpO2 replaces the one in the notes."""
    base, *added = text.split(ADDED_MARKER)
    v = _parse_vitals_block(base)
    for block in added:
        newer = _parse_vitals_block(block)
        for name, value in vars(newer).items():
            if name == "on_oxygen":
                if newer.spo2 is not None:        # air/oxygen belongs to the newly reported SpO2
                    v.on_oxygen = value
            elif value is not None:
                setattr(v, name, value)
    return v


def _parse_vitals_block(text: str) -> Vitals:
    """Pull age and vital signs out of free-text notes (formats used in typical clinical notes)."""
    v = Vitals()
    age = _number(r"\b(\d{1,3})(?:\+)?[- ](?:years?|yrs?|y)[- ]?old", text)
    months = _number(r"\b(\d{1,2})[- ]months?[- ]old", text)
    v.age_years = age if age is not None else (months / 12 if months is not None else None)
    rr = _number(r"(?:respiratory rate|\bRR)\s*[:=]?\s*(\d{1,3})", text)
    spo2 = _number(r"(?:SpO2|oxygen saturation|O2 sat\w*)\s*[:=]?\s*(\d{2,3})\s*%", text)
    bp = _number(r"(?:blood pressure|\bBP)\s*[:=]?\s*(\d{2,3})\s*/\s*\d{2,3}", text)
    hr = _number(r"(?:heart rate|pulse|\bHR)\s*[:=]?\s*(\d{2,3})", text)
    v.resp_rate, v.spo2, v.systolic_bp, v.heart_rate = (int(x) if x is not None else None for x in (rr, spo2, bp, hr))
    temp_c = _number(r"(?:temperature|temp)\s*[:=]?[^\n]*?(\d{2}(?:\.\d)?)\s*°?\s*C\b", text)
    temp_f = _number(r"(?:temperature|temp)\s*[:=]?\s*(\d{2,3}(?:\.\d)?)\s*°?\s*F\b", text)
    v.temp_c = temp_c if temp_c is not None else (round((temp_f - 32) * 5 / 9, 1) if temp_f is not None else None)
    v.on_oxygen = bool(re.search(r"SpO2[^\n]*\bon (?:\d+\s*L|oxygen|O2)\b", text, re.IGNORECASE))
    if re.search(r"\b(confus\w*|disoriented|drowsy|unresponsive|GCS\s*(?:[0-9]|1[0-4])\b)", text, re.IGNORECASE):
        v.alert = False
    elif re.search(r"\balert\b", text, re.IGNORECASE):
        v.alert = True
    return v


def _band(value: float, bands: list[tuple[float, int]]) -> int:
    """Score for `value` from ascending (upper_limit, score) bands; the last band is open-ended."""
    for upper, score in bands:
        if value <= upper:
            return score
    return bands[-1][1]


def news2(v: Vitals) -> tuple[int, int, list[str]]:
    """NEWS2 total, the highest single-parameter score, and per-parameter reasons (found values only)."""
    parts = []
    if v.resp_rate is not None:
        parts.append(("RR", v.resp_rate, _band(v.resp_rate, [(8, 3), (11, 1), (20, 0), (24, 2), (999, 3)])))
    if v.spo2 is not None:
        parts.append(("SpO2", v.spo2, _band(v.spo2, [(91, 3), (93, 2), (95, 1), (100, 0)])))
        parts.append(("Air/O2", "oxygen" if v.on_oxygen else "air", 2 if v.on_oxygen else 0))
    if v.systolic_bp is not None:
        parts.append(("Systolic BP", v.systolic_bp,
                      _band(v.systolic_bp, [(90, 3), (100, 2), (110, 1), (219, 0), (999, 3)])))
    if v.heart_rate is not None:
        parts.append(("HR", v.heart_rate, _band(v.heart_rate, [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (999, 3)])))
    if v.alert is not None:
        parts.append(("Consciousness", "alert" if v.alert else "new confusion", 0 if v.alert else 3))
    if v.temp_c is not None:
        parts.append(("Temp", f"{v.temp_c} C", _band(v.temp_c, [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (99, 2)])))
    total = sum(score for *_, score in parts)
    highest = max((score for *_, score in parts), default=0)
    return total, highest, [f"{name} {value} -> {score}" for name, value, score in parts]


def fast_breathing_limit(age_years: float | None) -> int:
    """WHO fast-breathing threshold (breaths/min) for the child's age; unknown age -> 1-5 y band."""
    age = age_years if age_years is not None else 1.0
    return 60 if age < 2 / 12 else 50 if age < 1 else 40 if age < 5 else 30 if age < 12 else 20


def who_child_signs(v: Vitals) -> tuple[str, list[str]]:
    """WHO IMCI pneumonia classification signs for a child: (level, reasons)."""
    reasons, level = [], ROUTINE
    if v.spo2 is not None and v.spo2 < 90:
        return EMERGENCY, [f"SpO2 {v.spo2}% < 90% (WHO: severe pneumonia)"]
    fast = fast_breathing_limit(v.age_years)
    if v.resp_rate is not None and v.resp_rate >= fast:
        level = PRIORITY
        reasons.append(f"fast breathing: RR {v.resp_rate} >= {fast}/min for age {v.age_years or 1:g} y")
    if v.spo2 is not None and v.spo2 < 92:
        level = PRIORITY
        reasons.append(f"SpO2 {v.spo2}% < 92%")
    return level, reasons


def _is_negated(text: str, start: int) -> bool:
    """True if the clause before `start` negates the sign or makes it conditional."""
    clause_start = max((m.end() for m in _CLAUSE_BOUNDARY.finditer(text, 0, start)), default=0)
    return bool(_NOT_PRESENT.search(text, clause_start, start))


def danger_signs(text: str) -> list[tuple[str, str]]:
    """Non-negated danger signs in the notes as (phrase found, level)."""
    found = []
    for pattern, level in NOTE_DANGER_SIGNS.items():
        for m in re.finditer(pattern, text, re.IGNORECASE):
            if not _is_negated(text, m.start()):
                found.append((m.group(0), level))
                break
    return found


def _worst(*levels: str) -> str:
    """Most urgent of the given levels."""
    order = [ROUTINE, PRIORITY, EMERGENCY]
    return max(levels, key=order.index)


def who_child_class(v: Vitals, signs: list[tuple[str, str]]) -> str:
    """WHO IMCI classification name, stated explicitly so the LLM cannot upgrade it
    (a live run called fast breathing + chest indrawing 'severe pneumonia', which it is not)."""
    general_danger = any(level == EMERGENCY for _, level in signs) or (v.spo2 is not None and v.spo2 < 90)
    indrawing = any(re.fullmatch(CHEST_INDRAWING, phrase, re.IGNORECASE) for phrase, _ in signs)
    fast = v.resp_rate is not None and v.resp_rate >= fast_breathing_limit(v.age_years)
    if general_danger:
        return "severe pneumonia or very severe disease (general danger sign or SpO2 < 90%)"
    if fast or indrawing:
        return "pneumonia, NOT severe (fast breathing and/or chest indrawing, no general danger sign)"
    return "no pneumonia signs"


def assess(text: str) -> TriageResult:
    """Triage the (de-identified) patient notes."""
    v = parse_vitals(text)
    signs = danger_signs(text)
    if v.age_years is not None and v.age_years < 16:
        level, reasons = who_child_signs(v)
        method = f"WHO IMCI child classification = {who_child_class(v, signs)}"
    else:
        total, highest, reasons = news2(v)
        found = len(reasons)  # one reason per NEWS2 parameter found (Air/O2 counts as its own parameter)
        level = EMERGENCY if total >= 7 else PRIORITY if total >= 5 or highest == 3 else ROUTINE
        method = f"NEWS2 = {total} ({found}/7 parameters found in the notes) + signs in the notes"
        if found == 0:
            method = "NEWS2 not computable (no vital signs in the notes) + signs in the notes"
    for phrase, sign_level in signs:
        level = _worst(level, sign_level)
        label = "danger sign" if sign_level == EMERGENCY else "warning sign"
        reasons.append(f"{label} in notes: '{phrase}' -> {sign_level}")
    return TriageResult(level, method, reasons)


def question_red_flags(question: str) -> list[str]:
    """Emergency symptoms mentioned in a chat question (negated mentions ignored)."""
    flags = []
    for pattern, label in QUESTION_RED_FLAGS.items():
        m = re.search(pattern, question, re.IGNORECASE)
        if m and not _is_negated(question, m.start()):
            flags.append(label)
    return flags
