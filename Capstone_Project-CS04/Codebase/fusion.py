"""Cross-modal fusion in code: compare image evidence with the notes, and list missing information.

cross_check() compares the BiomedCLIP tags with what the notes say, with fixed rules:
  - modality: imaging named in the notes (e.g. 'Chest X-ray', 'Brain MRI') vs the tagged modality
  - finding:  the finding named in the notes' assessment (pneumonia, tumour ...) checked against
              'normal' by BiomedCLIP (binary); multi-class tags are the fallback
  - age:      patient age in the notes vs the tagged age group (chest X-ray only; below 0.60 the
              tag is reported as UNCERTAIN because a two-way 0.5 is a coin flip)
Each line says AGREE / CONFLICT / WEAK and why, so the text LLM (and the user) can see where
the two modalities support or contradict each other instead of trusting either blindly.

missing_info() lists the details whose absence limits the assessment (e.g. NEWS2 parameters),
which drives the assistant's adaptive follow-up questions.
"""
import re

from image_tagger import ImageTags
from triage import Vitals

# Imaging named in the notes -> BiomedCLIP modality
NOTE_MODALITY = {
    r"chest x-?ray|\bcxr\b|chest radiograph": "chest X-ray",
    r"\bmri\b|magnetic resonance": "brain MRI",
    r"\bct\b|computed tomography": "CT scan",
}
# Terms in the notes -> BiomedCLIP finding label they correspond to
NOTE_FINDING = {
    r"pneumonia|consolidation": "pneumonia / consolidation",
    r"pleural effusion": "pleural effusion",
    r"cardiomegaly|enlarged heart": "cardiomegaly",
    r"pneumothorax": "pneumothorax",
    r"tumou?r|glioblastoma|glioma|mass|lesion|metasta": "brain tumor",
    r"stroke|infarct": "stroke / infarct",
    r"ha?emorrhage|bleed": "hemorrhage",
}
SUPPORT_PROB = 0.40      # multi-class tag probability at or above which the image supports a finding
VERIFY_PROB = 0.50       # binary 'finding vs normal': above -> AGREE, below -> CONFLICT
AGE_MIN_PROB = 0.60      # child/adult tag below this is a coin flip -> UNCERTAIN, never CONFLICT
CHILD_AGE = 16           # same age split as triage (NEWS2 adults vs WHO IMCI children)


def _first(patterns: dict[str, str], text: str) -> str | None:
    """Value of the first pattern found in text (case-insensitive), else None."""
    for pattern, value in patterns.items():
        if re.search(pattern, text, re.IGNORECASE):
            return value
    return None


def _assessment_text(notes: str) -> str:
    """The notes' assessment/impression/diagnosis lines (where the clinician's conclusion is)."""
    lines = re.findall(r"(?im)^(?:assessment|impression|diagnosis|working diagnosis)\s*:.*$", notes)
    return " ".join(lines) or notes


def note_finding(notes: str) -> str | None:
    """The image finding the notes' assessment points to (BiomedCLIP label name), if any."""
    return _first(NOTE_FINDING, _assessment_text(notes))


def cross_check(tags: ImageTags | None, notes: str, vitals: Vitals) -> list[str]:
    """Rule-based agreement lines between the image tags and the notes ([] if either is missing)."""
    if tags is None or not notes:
        return []
    lines = []
    note_modality = _first(NOTE_MODALITY, notes)
    if note_modality:
        verdict = "AGREE" if note_modality == tags.modality else "CONFLICT"
        lines.append(f"{verdict} modality: notes mention {note_modality}; image tagged as "
                     f"{tags.modality} ({tags.modality_prob:.2f})")
    finding = note_finding(notes)
    if finding and finding in tags.verified:          # preferred: binary notes-hypothesis check
        p = tags.verified[finding]
        verdict = "AGREE" if p >= VERIFY_PROB else "CONFLICT"
        lines.append(f"{verdict} finding: notes suggest {finding}; image vs normal = {p:.2f} "
                     f"({'looks like' if p >= VERIFY_PROB else 'looks more normal than'} {finding})")
    elif finding and tags.findings:                   # fallback: multi-class tags
        p = tags.prob(finding)
        top, top_p = tags.top_finding()
        if finding not in dict(tags.findings):
            lines.append(f"CANNOT COMPARE finding: notes suggest {finding}, not in the "
                         f"{tags.modality} label set")
        elif top == finding or p >= SUPPORT_PROB:
            lines.append(f"AGREE finding: notes suggest {finding}; image tag {finding} {p:.2f}")
        elif top == "normal":
            lines.append(f"CONFLICT finding: notes suggest {finding} ({p:.2f}) but the image "
                         f"is tagged normal ({top_p:.2f})")
        else:
            lines.append(f"WEAK finding: notes suggest {finding} ({p:.2f}); top image tag is "
                         f"{top} ({top_p:.2f})")
    if tags.age_group and vitals.age_years is not None:
        note_group = "child" if vitals.age_years < CHILD_AGE else "adult"
        group, p = tags.age_group
        verdict = "UNCERTAIN" if p < AGE_MIN_PROB else "AGREE" if group == note_group else "CONFLICT"
        lines.append(f"{verdict} age: notes describe a {vitals.age_years:g}-year-old ({note_group}); "
                     f"image tagged as {group} ({p:.2f}) - weak signal, verify the image belongs to this patient")
    return lines


def missing_info(vitals: Vitals, notes: str, has_image: bool) -> list[str]:
    """Details that are absent and would change the assessment, phrased as follow-up requests."""
    if not notes:
        return []
    asks = []
    if vitals.age_years is None:
        asks.append("patient age (selects NEWS2 for adults or WHO IMCI for children)")
    child = vitals.age_years is not None and vitals.age_years < CHILD_AGE
    needed = {"respiratory rate": vitals.resp_rate, "SpO2": vitals.spo2}
    if not child:
        needed.update({"heart rate": vitals.heart_rate, "systolic blood pressure": vitals.systolic_bp,
                       "temperature": vitals.temp_c, "level of consciousness": vitals.alert})
    absent = [name for name, value in needed.items() if value is None]
    if absent:
        method = "WHO IMCI" if child else "NEWS2"
        asks.append(f"{', '.join(absent)} ({method} uses them; type e.g. 'add RR 22')")
    if not re.search(r"allerg|nkda", notes, re.IGNORECASE):
        asks.append("drug allergies")
    if not has_image and _first(NOTE_MODALITY, notes):
        asks.append("the imaging named in the notes (run again with --image)")
    return asks
