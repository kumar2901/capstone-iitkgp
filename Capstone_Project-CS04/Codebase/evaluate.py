"""Offline evaluation (python main.py --evaluate): measures every component that does not need an LLM.

  1) De-identification: identifiers leaked from a fictional record; clinical numbers kept
  2) Triage: expected level per sample note + negation/condition edge cases
  3) Retrieval: hit@1 / hit@k on paraphrased questions, lexical TF-IDF vs BioBERT
  4) Normalisation, query routing, citation parsing, code-side source attribution
  5) BiomedCLIP: modality and finding accuracy on the sample images, age group on X-rays
  6) Cross-modal check (incl. the binary notes-hypothesis check): matched vs mismatched pairs
Gold labels below refer to the files in --data-dir; a missing file skips its checks.
"""
import copy
import re
import time
from pathlib import Path

from config import BIOMEDCLIP_MODEL, NOTE_ENCODER_MODEL
from conversation import classify_question, extract_citations
from deidentify import deidentify
from fusion import AGE_MIN_PROB, cross_check, note_finding
from image_tagger import tag_image, verify_finding
from medical_image import load_image
from note_index import EmbeddingIndex, LexicalIndex, attribute_sources, chunk_notes
from schemas import MedicalEntities, Medication
from text_processor import normalise
from triage import assess, danger_signs, parse_vitals

# Identifiers written into the fictional record (must all disappear)
IDENTIFIED_FILE = "patient_identified.txt"
IDENTIFIERS = ["Margaret Elaine Doe", "7781-4402", "03/14/1933", "42 Elm Street", "(555) 010-0142",
               "m.doe@example.com", "INS-4471-22", "Robert Doe", "555-010-0199", "Alan Grant",
               "93-year-old", "12 December 2026"]
# Clinical values (number + unit) that must survive de-identification
CLINICAL_NUMBER = re.compile(r"\d+(?:[.,]\d+)?\s*(?:%|mg|bpm|mmHg|C\b|F\b|kg|breaths|/uL|mg/L|ng/mL|mmol/L|L\b)")

TRIAGE_GOLD = {"patient_pneumonia.txt": "PRIORITY", "patient_mri.txt": "PRIORITY",
               "patient_notes.txt": "ROUTINE", "patient_adult_mismatch.txt": "EMERGENCY",
               IDENTIFIED_FILE: "EMERGENCY"}
# (text, should a danger/warning sign be found?)
NEGATION_CASES = [("No seizures, weakness or numbness.", False),
                  ("Review sooner if the child stops drinking.", False),
                  ("The patient had a seizure this morning.", True),
                  ("Denies chest indrawing; return if cyanosis appears.", False),
                  ("Lips look cyanotic on arrival.", True)]

# (file, question with few shared words, any of these substrings must be in the retrieved snippet)
RETRIEVAL_GOLD = [
    ("patient_pneumonia.txt", "Is the child breathing quickly?", ["Respiratory Rate: 42", "fast breathing"]),
    ("patient_pneumonia.txt", "Which antibiotic is planned?", ["amoxicillin"]),
    ("patient_pneumonia.txt", "How well is the blood oxygenated?", ["SpO2: 93%"]),
    ("patient_pneumonia.txt", "Is the kid allergic to any drug?", ["Allergies: None"]),
    ("patient_pneumonia.txt", "What did the blood tests show?", ["WBC", "CRP"]),
    ("patient_pneumonia.txt", "How high was the fever?", ["39.2C", "39.4C"]),
    ("patient_mri.txt", "Does anyone in the family have cancer?", ["glioblastoma"]),
    ("patient_mri.txt", "Can he see normally?", ["hemianopia"]),
    ("patient_mri.txt", "What painkiller does he take?", ["Acetaminophen"]),
    ("patient_mri.txt", "Is his muscle power normal?", ["5/5 strength"]),
    ("patient_mri.txt", "Which specialists will see him?", ["Neurosurgery"]),
    ("patient_notes.txt", "How is his blood pressure?", ["138/88"]),
    ("patient_notes.txt", "Which medicine lowers his cholesterol?", ["Atorvastatin"]),
    ("patient_notes.txt", "What are his sugar levels?", ["glucose", "HbA1c"]),
    ("patient_adult_mismatch.txt", "Is she allergic to anything?", ["Penicillin"]),
    ("patient_adult_mismatch.txt", "Does she cough up blood?", ["hemoptysis"]),
    ("patient_adult_mismatch.txt", "Are inflammation markers raised?", ["CRP", "Procalcitonin", "WBC"]),
    (IDENTIFIED_FILE, "Is she confused?", ["confus"]),
]

# Answer sentences for patient_pneumonia.txt: snippet text they restate, or None (not from the notes)
ATTRIBUTION_GOLD = [
    ("The planned antibiotic is high-dose oral amoxicillin 90 mg/kg/day in two divided doses.", "amoxicillin"),
    ("The child has a respiratory rate of 42 breaths per minute, which is fast for his age.", "Respiratory Rate"),
    ("His oxygen saturation is 93% on room air.", "SpO2: 93%"),
    ("The notes describe pneumonia, likely bacterial, in the right lower zone.", "Assessment"),
    ("There are crackles over the right lower zone on examination.", "crackles"),
    ("This means the patient needs review by a clinician today, but it is not severe.", None),
    ("Antibiotics are generally used to treat bacterial infections.", None),
    ("Please make sure the child drinks enough fluids at home.", None),
    ("The heart looks normal in size on the image.", None),
]

ROUTING_GOLD = [("What medicines is the patient taking?", "text"),
                ("Is there an opacity in the right lung?", "image"),
                ("Do the X-ray findings match the symptoms?", "multimodal"),
                ("How urgent is this?", "text")]
NORMALISE_GOLD = [("BID", "twice daily"), ("Q6H", "every 6 hours"), ("PRN", "as needed"),
                  ("daily", "once daily"), ("twice daily", "twice daily")]

# image -> (expected modality, expected top finding, expected age group or None)
IMAGE_GOLD = {"pneumonia_s1.jpeg": ("chest X-ray", "pneumonia / consolidation", "child"),
              "pneumonia_s2.jpeg": ("chest X-ray", "pneumonia / consolidation", "child"),
              "mri_s1.jpg": ("brain MRI", "brain tumor", None),
              "mri_ns1.jpeg": ("brain MRI", "normal", None)}
# (image, notes, expected finding verdict, expected age verdict or None for MRIs)
PAIR_GOLD = [("pneumonia_s1.jpeg", "patient_pneumonia.txt", "AGREE", "AGREE"),
             ("pneumonia_s2.jpeg", "patient_pneumonia.txt", "AGREE", "AGREE"),
             ("pneumonia_s1.jpeg", "patient_adult_mismatch.txt", "AGREE", "CONFLICT"),
             ("mri_s1.jpg", "patient_mri.txt", "AGREE", None),
             ("mri_ns1.jpeg", "patient_mri.txt", "CONFLICT", None)]


def _read(data: Path, name: str) -> str | None:
    """Text of a sample file, or None if it is not in the data folder."""
    path = data / name
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _row(name: str, passed: int, total: int, note: str = "") -> None:
    """Print one result line: name, passed/total, percentage, note."""
    pct = f"{100 * passed / total:5.1f}%" if total else "  n/a "
    print(f"  {name:<44} {passed:>3}/{total:<3} {pct}  {note}")


def eval_deidentification(data: Path) -> None:
    """Leaked identifiers (fictional record) and clinical values kept (all notes)."""
    text = _read(data, IDENTIFIED_FILE)
    if text:
        masked, _ = deidentify(text)
        leaked = [i for i in IDENTIFIERS if i in masked]
        _row("identifiers removed (fictional record)", len(IDENTIFIERS) - len(leaked), len(IDENTIFIERS),
             f"leaked: {leaked}" if leaked else "")
    kept = total = 0
    for name in TRIAGE_GOLD:
        raw = _read(data, name)
        if raw is None:
            continue
        before = CLINICAL_NUMBER.findall(raw)
        after = CLINICAL_NUMBER.findall(deidentify(raw)[0])
        total += len(before)
        kept += sum(1 for v in before if v in after)
    _row("clinical values kept (all notes)", kept, total)


def eval_triage(data: Path) -> None:
    """Expected triage level per note and negation/condition handling."""
    ok = n = 0
    for name, expected in TRIAGE_GOLD.items():
        text = _read(data, name)
        if text is None:
            continue
        result = assess(deidentify(text)[0])
        n += 1
        ok += result.level == expected
        print(f"    {name:<30} {result.level:<10} (expected {expected}) {result.method}")
    _row("triage level as expected", ok, n)
    neg_ok = sum(bool(danger_signs(t)) == present for t, present in NEGATION_CASES)
    _row("negated / conditional signs handled", neg_ok, len(NEGATION_CASES))


def _retrieval_scores(make_index, data: Path, k: int) -> tuple[int, int, int, float]:
    """(hit@1, hit@k, questions, seconds) for one index type over RETRIEVAL_GOLD."""
    hit1 = hitk = n = 0
    indexes: dict[str, object] = {}
    start = time.perf_counter()
    for name, question, answers in RETRIEVAL_GOLD:
        text = _read(data, name)
        if text is None:
            continue
        if name not in indexes:
            indexes[name] = make_index(chunk_notes(deidentify(text)[0]))
        results = indexes[name].search(question, k)
        found = [any(a.lower() in s.text.lower() for a in answers) for s, _ in results]
        n += 1
        hit1 += bool(found and found[0])
        hitk += any(found)
    return hit1, hitk, n, time.perf_counter() - start


def eval_retrieval(data: Path, encoder: str, k: int) -> None:
    """Paraphrased questions: does the right note snippet come back? Lexical vs BioBERT."""
    candidates = [("lexical TF-IDF", LexicalIndex)]
    if encoder != "lexical":
        candidates.append(("BioBERT embeddings", lambda sn: EmbeddingIndex(sn, NOTE_ENCODER_MODEL)))
    for label, make in candidates:
        try:
            h1, hk, n, secs = _retrieval_scores(make, data, k)
        except Exception as exc:  # sentence-transformers missing or model not downloadable
            print(f"  {label}: skipped ({str(exc)[:100]})")
            continue
        _row(f"retrieval hit@1 - {label}", h1, n)
        _row(f"retrieval hit@{k} - {label}", hk, n, f"{secs:.1f}s incl. loading")


def eval_attribution(data: Path) -> None:
    """Code-side source attribution: correct snippet for restated facts, nothing for the rest."""
    text = _read(data, "patient_pneumonia.txt")
    if text is None:
        return
    snippets = chunk_notes(deidentify(text)[0])
    correct = 0
    for sentence, expected in ATTRIBUTION_GOLD:
        found = attribute_sources(sentence, snippets)
        if expected is None:
            correct += not found
        else:
            correct += bool(found) and expected.lower() in found[0][1].text.lower()
    _row("source attribution (restated -> right snippet)", correct, len(ATTRIBUTION_GOLD))


def eval_rules() -> None:
    """Dose-frequency normalisation, query routing and citation parsing on fixed inputs."""
    ok = 0
    for raw, expected in NORMALISE_GOLD:
        e = normalise(MedicalEntities(medications=[Medication(name="X", frequency=raw)]), "")
        ok += e.medications[0].frequency == expected
    _row("dose-frequency normalisation", ok, len(NORMALISE_GOLD))
    ok = sum(classify_question(q, True, True) == t for q, t in ROUTING_GOLD)
    _row("query routing (text / image / multimodal)", ok, len(ROUTING_GOLD))
    cites = extract_citations("Opacity [IMG-Q] matches crackles [N3, N7]; [NAME] is masked [TRIAGE].")
    _row("citation parsing", int(cites == ["IMG-Q", "N3", "N7", "TRIAGE"]), 1, str(cites))


def eval_images(data: Path, tagger: str) -> None:
    """BiomedCLIP modality / finding / age-group accuracy and the cross-modal check."""
    if tagger == "none":
        print("  BiomedCLIP: skipped (--tagger none)")
        return
    tags, images, start = {}, {}, time.perf_counter()
    for name in IMAGE_GOLD:
        if (data / name).is_file():
            images[name] = load_image(str(data / name))[0]
            t = tag_image(images[name], tagger, BIOMEDCLIP_MODEL)
            if t is None:
                print("  BiomedCLIP: not available (install torch + open_clip_torch); skipped")
                return
            tags[name] = t
            print(f"    {name:<20} {t.format()}")
    mod = sum(tags[n].modality == IMAGE_GOLD[n][0] for n in tags)
    fin = sum((tags[n].top_finding() or ("", 0))[0] == IMAGE_GOLD[n][1] for n in tags)
    ages = [n for n in tags if IMAGE_GOLD[n][2]]
    age = sum(tags[n].age_group is not None and tags[n].age_group[0] == IMAGE_GOLD[n][2]
              and tags[n].age_group[1] >= AGE_MIN_PROB for n in ages)
    _row("BiomedCLIP modality correct", mod, len(tags), f"{time.perf_counter() - start:.1f}s incl. loading")
    _row("BiomedCLIP top finding correct (multi-class)", fin, len(tags))
    _row(f"BiomedCLIP age group correct, p>={AGE_MIN_PROB}", age, len(ages))
    finding_ok = age_ok = n_find = n_age = 0
    for image, notes_file, want_finding, want_age in PAIR_GOLD:
        text = _read(data, notes_file)
        if image not in tags or text is None:
            continue
        notes = deidentify(text)[0]
        pair_tags = copy.deepcopy(tags[image])         # the notes hypothesis is per pair
        finding = note_finding(notes)
        if finding:
            verify_finding(images[image], pair_tags, finding)
        lines = cross_check(pair_tags, notes, parse_vitals(notes))
        verdict = {line.split()[1].rstrip(":"): line.split()[0] for line in lines}
        n_find += 1
        finding_ok += verdict.get("finding") == want_finding
        if want_age:
            n_age += 1
            age_ok += verdict.get("age") == want_age
        print(f"    {image} + {notes_file}: finding {verdict.get('finding')} (want {want_finding})"
              + (f", age {verdict.get('age')} (want {want_age})" if want_age else ""))
    _row("cross-check finding verdict correct", finding_ok, n_find)
    _row("cross-check age verdict correct", age_ok, n_age, "UNCERTAIN counts as wrong")


def run_evaluation(data_dir: str, tagger: str, encoder: str, k: int) -> None:
    """Run every offline check and print a results table."""
    data = Path(data_dir)
    if not data.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}")
    print("\n1) De-identification"); eval_deidentification(data)
    print("\n2) Rule-based triage"); eval_triage(data)
    print(f"\n3) Note retrieval ({len(RETRIEVAL_GOLD)} paraphrased questions, k={k})"); eval_retrieval(data, encoder, k)
    print("\n4) Normalisation, routing, citations, attribution"); eval_rules(); eval_attribution(data)
    print("\n5-6) BiomedCLIP tagging and cross-modal check"); eval_images(data, tagger)
    print()
