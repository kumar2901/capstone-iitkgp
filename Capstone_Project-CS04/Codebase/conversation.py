"""Conversation engine: fuses image and text evidence into a multi-turn, evidence-cited chat.

Pipeline per session
  A) image  -> general vision LLM description [IMG] + BiomedCLIP zero-shot tags [TAG]
  B) notes  -> de-identify -> rule-based triage [TRIAGE] -> text LLM entity extraction
            -> BioBERT index of numbered note snippets [N#]
  C) fusion -> rule-based cross-modal check [CHECK] + list of missing information
  D) chat   -> each question is de-identified, screened for red flags and routed to a query
               type (text / image / multimodal); the relevant note snippets are retrieved and
               image questions trigger a focused re-check [IMG-Q]; the answer must cite its
               sources, the cited tags are verified in code, and answer sentences are matched
               to the note snippets they restate (code-side attribution, shown under the answer).
Commands: 'image <q>' re-checks the image, 'add <info>' adds patient details and re-runs
triage (dynamic triage), 'summary', 'triage', 'history', 'quit'.

Robustness: every LLM/API call is retried with back-off; a failed turn is undone instead of
crashing; the conversation is always saved (even on error or Ctrl+C); a disclaimer is
appended in code to every answer.
"""
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from chat_history import ChatHistory
from config import ANSWER_DISCLAIMER, BIOMEDCLIP_MODEL, MEDICAL_DISCLAIMER, NOTE_ENCODER_MODEL
from deidentify import audit_line, deidentify
from fusion import cross_check, missing_info, note_finding
from image_analyzer import analyze_image
from image_tagger import ImageTags, tag_image, verify_finding
from medical_image import load_image
from note_index import attribute_sources, build_index, format_evidence
from prompts import CONVERSATION_SYSTEM, QUERY_INSTRUCTIONS
from text_processor import extract_entities, render
from triage import ADDED_MARKER, ADVICE, EMERGENCY, TriageResult, assess, parse_vitals, question_red_flags

log = logging.getLogger(__name__)

# Words that signal a question about the image itself -> re-query the vision model
VISUAL_TERMS = ("image", "x-ray", "xray", "scan", "mri", "ct ", "film", "radiograph",
                "opacity", "lesion", "shadow", "visible", "see ", "look", "left lung", "right lung")
# Words that ask to relate the two modalities -> multimodal query
LINK_TERMS = ("correlat", "consistent", "match", "agree", "compare", "symptom", "explain the",
              "fit with", "support", "together", "notes")
CITATION = re.compile(r"^(N\d+|IMG-Q|IMG|TAG|TRIAGE|CHECK)$")
RETRY_ATTEMPTS = 3
KEEP_FOCUSED = 2          # focused image re-checks kept in the context for later turns


@dataclass
class Session:
    """Everything known about the current case, shared by all turns."""
    llm: object
    image_path: str | None = None
    vision: dict = field(default_factory=dict)
    tagger: str = "auto"
    encoder: str = "auto"
    top_k: int = 4
    notes: str = ""                       # de-identified notes (+ details added in the chat)
    image_desc: str | None = None
    tags: ImageTags | None = None
    image_obj: object = None              # pre-processed PIL image kept for BiomedCLIP checks
    entities_text: str | None = None
    entities_json: dict | None = None
    triage: TriageResult | None = None
    checks: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    focused: list[str] = field(default_factory=list)
    asked: set[str] = field(default_factory=set)       # missing details already asked for
    index: object = None
    history: ChatHistory = field(default_factory=ChatHistory)
    turns: list[dict] = field(default_factory=list)   # per-turn evidence log (saved with the chat)


def with_retry(fn, what: str, attempts: int = RETRY_ATTEMPTS):
    """Call fn(); on any error (rate limit, network) wait 2s, 4s ... and retry, then re-raise."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # provider SDKs raise many different error types
            if attempt == attempts:
                raise
            wait = 2 ** attempt
            log.warning("%s failed (%s); retrying in %ds [%d/%d]", what, str(exc)[:80], wait, attempt, attempts)
            time.sleep(wait)


def ensure_disclaimer(answer: str) -> str:
    """Guarantee every answer ends with a disclaimer, even if the model forgot it."""
    if "consult a healthcare professional" in answer.lower() or ANSWER_DISCLAIMER in answer:
        return answer
    return f"{answer.rstrip()}\n\n{ANSWER_DISCLAIMER}"


def is_visual_question(question: str) -> bool:
    """True if the question is about what the image shows (so the vision model should look again)."""
    q = f" {question.lower()} "
    return any(term in q for term in VISUAL_TERMS)


def classify_question(question: str, has_image: bool, has_notes: bool) -> str:
    """Route a question to a prompt template: 'image', 'multimodal' or 'text'."""
    q = question.lower()
    visual = has_image and is_visual_question(question)
    if has_image and has_notes and (any(t in q for t in LINK_TERMS) or (visual and "notes" in q)):
        return "multimodal"
    if visual or (has_image and not has_notes):
        return "image"
    return "text"


def extract_citations(answer: str) -> list[str]:
    """Source tags cited in an answer, e.g. '[N2, N5]' or '[IMG]' -> ['N2', 'N5', 'IMG'].
    Privacy placeholders such as [NAME] or [DATE] are not citations and are ignored."""
    cited = []
    for group in re.findall(r"\[([^\[\]]{1,60})\]", answer):
        for token in re.split(r"[,;]\s*|\s+", group.strip()):
            if CITATION.match(token) and token not in cited:
                cited.append(token)
    return cited


# ---------------------------------------------------------------- session building
def analyse_image(s: Session, question: str) -> None:
    """Phase A: general vision LLM description + BiomedCLIP tags (each may fail independently)."""
    print("Analysing image...")
    try:
        s.image_desc = with_retry(lambda: analyze_image(s.image_path, question=question, **s.vision),
                                  "vision LLM")
        print(f"\n📋 Image analysis [IMG]:\n{s.image_desc}\n")
    except Exception as exc:
        print(f"⚠️ Vision LLM failed: {str(exc)[:150]}\n")
    if s.tagger != "none":
        s.image_obj, _ = load_image(s.image_path, s.vision.get("enhance", False))
        s.tags = tag_image(s.image_obj, s.tagger, BIOMEDCLIP_MODEL)
        if s.tags:
            print(f"🏷️  BiomedCLIP tags [TAG] (zero-shot, not a diagnosis): {s.tags.format()}\n")
    if s.image_desc is None and s.tags is None:
        print("Continuing without the image.\n")
        s.image_path = None


def refresh_rules(s: Session) -> None:
    """Re-run everything computed by rules from the notes: triage, retrieval index, cross-check,
    missing information. Called after loading the notes and after every 'add'."""
    s.triage = assess(s.notes)
    s.index = build_index(s.notes, s.encoder, NOTE_ENCODER_MODEL)
    finding = note_finding(s.notes)
    if s.tags and finding:                 # BiomedCLIP checks the notes' finding against 'normal'
        verify_finding(s.image_obj, s.tags, finding)
    vitals = parse_vitals(s.notes)
    s.checks = cross_check(s.tags, s.notes, vitals)
    s.missing = missing_info(vitals, s.notes, has_image=s.image_path is not None)


def process_notes(s: Session, raw: str) -> None:
    """Phase B + C: de-identify, triage, extract entities, index the notes, cross-check."""
    s.notes, counts = deidentify(raw)
    print(f"[privacy] De-identification: {audit_line(counts)}")
    refresh_rules(s)
    print(f"\n{s.triage.format()}\n")
    print("Extracting medical entities...")
    try:
        entities = with_retry(lambda: extract_entities(s.llm, s.notes), "text LLM")
        s.entities_text, s.entities_json = render(entities), entities.model_dump()
        print(f"\nPatient entities (normalised):\n{s.entities_text}\n")
    except Exception as exc:
        print(f"WARNING: entity extraction failed: {str(exc)[:150]}\nUsing the note snippets only.\n")
    print(f"[retrieval] {len(s.index.snippets)} note snippets indexed with {s.index.name}")
    if s.checks:
        print("\nCross-modal check [CHECK]:\n" + "\n".join(f"  - {c}" for c in s.checks))
    if s.missing:
        print("\nMissing information:\n" + "\n".join(f"  - {m}" for m in s.missing))
    print()


def build_context(s: Session, snippets: str | None = None, red_flags: list[str] | None = None) -> str:
    """Evidence blocks for the system prompt, each labelled with the tag the answer must cite."""
    parts = []
    if s.image_desc:
        parts.append(f"[IMG] GENERAL IMAGE ANALYSIS (vision LLM):\n{s.image_desc}")
    for focused in s.focused:
        parts.append(f"[IMG-Q] {focused}")
    if s.tags:
        parts.append(f"[TAG] BIOMEDCLIP TAGS (zero-shot probabilities over a fixed label set):\n{s.tags.format()}")
    if s.entities_text:
        parts.append(f"PATIENT ENTITIES (extracted from the notes; cite the note snippets):\n{s.entities_text}")
    if snippets:
        parts.append(f"RELEVANT NOTE SNIPPETS:\n{snippets}")
    if s.triage:
        parts.append(f"[TRIAGE] RULE-BASED {s.triage.format()}")
    if s.checks:
        parts.append("[CHECK] CROSS-MODAL CHECK (rules: notes vs BiomedCLIP tags):\n"
                     + "\n".join(f"- {c}" for c in s.checks))
    if s.missing:
        parts.append("MISSING INFORMATION:\n" + "\n".join(f"- {m}" for m in s.missing))
    if red_flags:
        parts.append(f"USER-REPORTED RED FLAGS: {', '.join(red_flags)} -> {EMERGENCY}")
    if not parts:
        parts.append("No image or patient text provided. Answer general medical questions only.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- one turn
def screen_question(question: str) -> tuple[str, list[str]]:
    """De-identify a user question and return (masked question, emergency red flags in it)."""
    masked, counts = deidentify(question)
    if counts:
        print(f"[privacy] Question de-identified ({audit_line(counts)})")
    flags = question_red_flags(masked)
    if flags:
        print(f"\n[!] Possible emergency ({', '.join(flags)}): {ADVICE[EMERGENCY]}.\n")
    return masked, flags


def _history_to_messages(system_prompt: str, history: ChatHistory):
    """Convert stored history into LangChain messages, prefixed by the system prompt."""
    msgs = [SystemMessage(content=system_prompt)]
    for m in history.get_messages():
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
    return msgs


def ask(s: Session, question: str, query_type: str, context: str) -> str:
    """Answer one question with the text LLM using history + evidence context.

    On failure the user turn is removed again (history stays consistent) and the error is raised.
    """
    system_prompt = CONVERSATION_SYSTEM.format(context=context, query_type=query_type,
                                               query_instructions=QUERY_INSTRUCTIONS[query_type])
    s.history.add("user", question)
    try:
        response = with_retry(lambda: s.llm.invoke(_history_to_messages(system_prompt, s.history)), "text LLM")
    except Exception:
        s.history.pop_last()
        raise
    # Reasoning models may prepend <think>...</think>; keep only the final answer
    answer = re.sub(r"<think>.*?</think>", "", response.content, flags=re.DOTALL | re.IGNORECASE).strip()
    answer = ensure_disclaimer(answer)
    s.history.add("assistant", answer)
    return answer


def look_again(s: Session, question: str) -> None:
    """Send a follow-up question back to the vision model; keep its answer as [IMG-Q] evidence."""
    try:
        print("🔍 Re-examining the image for this question...")
        focused = with_retry(lambda: analyze_image(s.image_path, question=question, **s.vision), "vision LLM")
        s.focused = (s.focused + [f"FOCUSED IMAGE RE-CHECK (question: {question}):\n{focused}"])[-KEEP_FOCUSED:]
    except Exception as exc:
        print(f"⚠️ Could not re-examine the image ({str(exc)[:100]}). Using the earlier analysis.")


def answer_turn(s: Session, question: str, force_image: bool = False, red_flags: list[str] | None = None,
                relook: bool = True) -> str:
    """Route, retrieve, (re-)look at the image if needed, answer, and verify the citations.
    relook=False skips the focused re-check (single-question mode: phase A already asked it)."""
    query_type = "image" if force_image else classify_question(question, s.image_path is not None, bool(s.notes))
    if relook and s.image_path and query_type in ("image", "multimodal") and \
            (force_image or is_visual_question(question)):
        look_again(s, question)
    results = s.index.search(question, s.top_k) if s.index else []
    snippets = format_evidence(results) if results else None
    if s.index and not s.entities_text:       # no entities -> give the model every snippet
        snippets = format_evidence([(sn, 1.0) for sn in s.index.snippets])
    answer = ask(s, question, query_type, build_context(s, snippets, red_flags))
    cited = extract_citations(answer)
    valid = {"TRIAGE"} if s.triage else set()
    valid |= {"IMG"} if s.image_desc else set()
    valid |= {"IMG-Q"} if s.focused else set()
    valid |= {"TAG"} if s.tags else set()
    valid |= {"CHECK"} if s.checks else set()
    valid |= {sn.id for sn in (s.index.snippets if s.index else [])}
    unknown = [c for c in cited if c not in valid]
    # Code-side attribution: note snippets that answer sentences restate (even if not cited)
    attributed = attribute_sources(answer, s.index.snippets) if s.index else []
    sources, seen = [], set()
    for _, snippet, score in attributed:
        if snippet.id not in seen:
            seen.add(snippet.id)
            sources.append(f"[{snippet.id}] ({score:.2f}) {snippet.text[:90]}")
    s.turns.append({"question": question, "query_type": query_type,
                    "retrieved": [sn.id for sn, _ in results], "cited": cited, "unknown_citations": unknown,
                    "attributed": sorted(seen)})
    print(f"[evidence] type={query_type}; retrieved {', '.join(sn.id for sn, _ in results) or '-'}; "
          f"cited {', '.join(cited) or 'nothing'}"
          + (f"; NOT in the evidence: {', '.join(unknown)}" if unknown else ""))
    if sources:
        answer += "\n\n📎 Note evidence (matched in code):\n" + "\n".join(f"  {line}" for line in sources)
    follow = follow_up(s, answer)
    if follow:
        answer += f"\n\n❓ {follow}"
    return answer


# 'Follow-up:' with any hyphen-like character (models also write U+2011 'Follow‑up') or none,
# optionally in bold, e.g. '**Follow‑up:**'
_FOLLOW_UP_LINE = re.compile(r"follow\s*[-‐-―−]?\s*up\W{0,3}:", re.IGNORECASE)


def follow_up(s: Session, answer: str) -> str | None:
    """Adaptive follow-up enforced in code: if the model wrote no 'Follow-up:' line, ask for the
    next missing detail that would change the assessment (each detail asked once)."""
    if _FOLLOW_UP_LINE.search(answer):       # the model already asked one -> do not ask twice
        return None
    for item in s.missing:
        if item not in s.asked:
            s.asked.add(item)
            return f"Follow-up: could you provide the {item}?"
    return None


def add_info(s: Session, text: str) -> None:
    """'add <info>': de-identify new patient details, append them to the notes and re-run the
    rules, so triage reacts to what the user reports (dynamic triage guidance)."""
    masked, counts = deidentify(text)
    if counts:
        print(f"[privacy] Added text de-identified ({audit_line(counts)})")
    before = s.triage.level if s.triage else None
    s.notes = f"{s.notes}\n\n{ADDED_MARKER} {masked}\n"
    refresh_rules(s)
    change = f"{before} -> {s.triage.level}" if before and before != s.triage.level else f"still {s.triage.level}"
    print(f"\nUpdated triage ({change}):\n{s.triage.format()}\n")
    if s.missing:
        print("Still missing: " + "; ".join(s.missing) + "\n")


# ---------------------------------------------------------------- main loop
def run_conversation(llm, image_path: str | None, text_path: str | None,
                     vision_provider: str = "ollama", vision_model: str | None = None,
                     vision_key: str | None = None, enhance: bool = False,
                     single_question: str | None = None, save_path: str | None = None,
                     tagger: str = "auto", encoder: str = "auto", top_k: int = 4) -> None:
    """Run the medical conversation (interactive, or answer single_question and exit)."""
    if text_path and not Path(text_path).is_file():
        raise SystemExit(f"Patient text file not found: {text_path}")
    s = Session(llm=llm, image_path=image_path, tagger=tagger, encoder=encoder, top_k=top_k,
                vision={"vision_provider": vision_provider, "model": vision_model,
                        "api_key": vision_key, "enhance": enhance})
    print(f"\n{MEDICAL_DISCLAIMER}\n")
    try:
        if image_path:
            analyse_image(s, single_question or "Describe this medical image in detail.")
        if text_path:
            process_notes(s, Path(text_path).read_text(encoding="utf-8", errors="ignore"))

        if single_question:
            # the vision model already saw this exact question in phase A
            question, flags = screen_question(single_question)
            answer = answer_turn(s, question, red_flags=flags, relook=False)
            print(f"\nAssistant: {answer}\n")
            return

        print("Ask questions. Commands: 'image <question>' re-check the image | 'add <details>' add "
              "patient details and re-triage | 'summary' | 'triage' | 'history' | 'quit'\n")
        while True:
            try:
                q = input("👤 You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            cmd = q.lower()
            if not re.search(r"[A-Za-z0-9]", q):   # empty or punctuation only (e.g. a stray '?')
                if q:
                    print("(no question text - please type a question or a command)\n")
                continue
            if cmd in ("quit", "exit", "done"):
                break
            if cmd == "history":
                print(s.history.format_for_display())
                continue
            if cmd == "triage":
                print(f"\n{s.triage.format() if s.triage else 'TRIAGE: no patient notes given.'}\n")
                continue
            if cmd == "summary":
                print(f"\n{s.entities_text or 'No entities extracted.'}\n"
                      + (f"\nBiomedCLIP: {s.tags.format()}" if s.tags else "")
                      + ("\nCross-modal check:\n" + "\n".join(f"  - {c}" for c in s.checks) if s.checks else "")
                      + "\n")
                continue
            if cmd.startswith("add "):
                add_info(s, q[4:].strip())
                continue
            force = cmd.startswith("image ")
            if force:
                q = q[6:].strip()
            q, flags = screen_question(q)
            try:
                print(f"\n🤖 {answer_turn(s, q, force, flags)}\n")
            except Exception as exc:
                print(f"\n⚠️ Could not get an answer ({str(exc)[:150]}). "
                      f"Your conversation is kept — please try again.\n")
    finally:
        # Always save, even after an error or Ctrl+C
        if save_path and len(s.history):
            s.history.save(save_path, meta={
                "triage": s.triage.format() if s.triage else None,
                "biomedclip_tags": s.tags.format() if s.tags else None,
                "entities": s.entities_json, "cross_modal_check": s.checks,
                "missing_information": s.missing, "turns": s.turns})
            print(f"Conversation saved to {save_path}")
