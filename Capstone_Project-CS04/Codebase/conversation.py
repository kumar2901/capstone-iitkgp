"""Conversation engine: chains vision description + patient summary into a multi-turn text-LLM chat.

Privacy and safety: patient notes and every question are de-identified before any LLM
sees them, and a rule-based triage level (NEWS2 / WHO) is computed from the notes and
added to the context; emergency symptoms typed in the chat are flagged immediately.

Robustness: every LLM/API call is retried with back-off; a failed turn is reported and
undone instead of crashing; the conversation is always saved (even on error or Ctrl+C);
visual follow-up questions are sent back to the vision model; and a disclaimer is
appended in code to every answer.
"""
import logging
import re
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from chat_history import ChatHistory
from config import ANSWER_DISCLAIMER, MEDICAL_DISCLAIMER
from deidentify import audit_line, deidentify
from image_analyzer import analyze_image
from prompts import CONVERSATION_SYSTEM
from text_processor import process_patient_text
from triage import ADVICE, EMERGENCY, assess, question_red_flags

log = logging.getLogger(__name__)

# Words that signal a question about the image itself -> re-query the vision model
VISUAL_TERMS = ("image", "x-ray", "xray", "scan", "mri", "ct ", "film", "radiograph",
                "opacity", "lesion", "shadow", "visible", "see ", "look", "left lung", "right lung")
RETRY_ATTEMPTS = 3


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
    if "healthcare professional" in answer.lower():
        return answer
    return f"{answer.rstrip()}\n\n{ANSWER_DISCLAIMER}"


def is_visual_question(question: str) -> bool:
    """True if the question is about what the image shows (so the vision model should look again)."""
    q = f" {question.lower()} "
    return any(term in q for term in VISUAL_TERMS)


def build_context(image_desc: str | None, text_summary: str | None, triage_text: str | None = None) -> str:
    """Combine the image analysis, patient summary and triage result into the system-prompt context."""
    parts = []
    if image_desc:
        parts.append(f"IMAGE ANALYSIS:\n{image_desc}")
    if text_summary:
        parts.append(f"PATIENT INFORMATION:\n{text_summary}")
    if triage_text:
        parts.append(f"RULE-BASED {triage_text}")
    if not parts:
        parts.append("No image or patient text provided. Answer general medical questions only.")
    return "\n\n".join(parts)


def screen_question(question: str, context: str) -> tuple[str, str]:
    """De-identify a user question and flag emergency symptoms in it.

    Returns (masked question, context). Red flags are printed at once and added to the
    context so the LLM addresses them first.
    """
    masked, counts = deidentify(question)
    if counts:
        print(f"[privacy] Question de-identified ({audit_line(counts)})")
    flags = question_red_flags(masked)
    if flags:
        print(f"\n[!] Possible emergency ({', '.join(flags)}): {ADVICE[EMERGENCY]}.\n")
        context += f"\n\nUSER-REPORTED RED FLAGS: {', '.join(flags)} -> {EMERGENCY}"
    return masked, context


def _history_to_messages(system_prompt: str, history: ChatHistory):
    """Convert stored history into LangChain messages, prefixed by the system prompt."""
    msgs = [SystemMessage(content=system_prompt)]
    for m in history.get_messages():
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
    return msgs


def ask(llm, question: str, history: ChatHistory, context: str) -> str:
    """Answer one question with the text LLM using history + context.

    On failure the user turn is removed again (history stays consistent) and the error is raised.
    """
    system_prompt = CONVERSATION_SYSTEM.format(context=context)
    history.add("user", question)
    try:
        response = with_retry(lambda: llm.invoke(_history_to_messages(system_prompt, history)), "text LLM")
    except Exception:
        history.pop_last()
        raise
    # Reasoning models may prepend <think>...</think>; keep only the final answer
    answer = re.sub(r"<think>.*?</think>", "", response.content, flags=re.DOTALL | re.IGNORECASE).strip()
    answer = ensure_disclaimer(answer)
    history.add("assistant", answer)
    return answer


def look_again(image_path: str, question: str, vision: dict) -> str | None:
    """Send a follow-up question back to the vision model; returns its answer or None on failure."""
    try:
        print("🔍 Re-examining the image for this question...")
        return with_retry(lambda: analyze_image(image_path, question=question, **vision), "vision LLM")
    except Exception as exc:
        print(f"⚠️ Could not re-examine the image ({str(exc)[:100]}). Using the earlier analysis.")
        return None


def answer_turn(llm, question: str, history: ChatHistory, context: str,
                image_path: str | None, vision: dict, force_image: bool = False) -> tuple[str, str]:
    """Answer one turn; for visual questions the vision model looks at the image again first.

    Returns (answer, updated_context). Focused image findings are kept in the context
    so later turns can use them too.
    """
    if image_path and (force_image or is_visual_question(question)):
        focused = look_again(image_path, question, vision)
        if focused:
            context += f"\n\nFOCUSED IMAGE ANALYSIS (question: {question}):\n{focused}"
    return ask(llm, question, history, context), context


def run_conversation(llm, image_path: str | None, text_path: str | None,
                     vision_provider: str = "ollama", vision_model: str | None = None,
                     vision_key: str | None = None, enhance: bool = False,
                     single_question: str | None = None, save_path: str | None = None):
    """Run the medical conversation.

    1) Analyse the image (if provided) with the vision model (Ollama, Groq or OpenAI)
    2) De-identify the patient text, triage it with fixed rules, then summarise it with the text LLM
    3) Interactive chat (or answer single_question and exit). Commands: 'image <question>'
       forces a new look at the image, 'triage', 'history', 'quit'.
    """
    if text_path and not Path(text_path).is_file():
        raise SystemExit(f"Patient text file not found: {text_path}")
    vision = {"vision_provider": vision_provider, "model": vision_model, "api_key": vision_key,
              "enhance": enhance}
    history = ChatHistory()
    print(f"\n{MEDICAL_DISCLAIMER}\n")

    try:
        # Phase A: image analysis (a failure here continues without the image instead of crashing)
        image_desc = None
        if image_path:
            print("Analysing image...")
            question = single_question or "Describe this medical image in detail."
            try:
                image_desc = with_retry(lambda: analyze_image(image_path, question=question, **vision),
                                        "vision LLM")
                print(f"\n📋 Image analysis:\n{image_desc}\n")
            except Exception as exc:
                print(f"⚠️ Image analysis failed: {str(exc)[:150]}\nContinuing without the image.\n")
                image_path = None

        # Phase B: patient text -> de-identify (before any LLM) -> rule-based triage -> LLM summary
        text_summary, triage_text = None, None
        if text_path:
            raw = Path(text_path).read_text(encoding="utf-8", errors="ignore")
            notes, counts = deidentify(raw)
            print(f"[privacy] De-identification: {audit_line(counts)}")
            triage_text = assess(notes).format()
            print(f"\n{triage_text}\n")
            print("Processing patient information...")
            try:
                text_summary = with_retry(lambda: process_patient_text(llm, notes), "text LLM")
                print(f"\nPatient summary:\n{text_summary}\n")
            except Exception as exc:
                print(f"WARNING: Patient summary failed: {str(exc)[:150]}\nUsing the de-identified notes instead.\n")
                text_summary = notes

        context = build_context(image_desc, text_summary, triage_text)

        # Phase C: conversation
        if single_question:
            # the vision model already saw this exact question in Phase A
            question, context = screen_question(single_question, context)
            answer = ask(llm, question, history, context)
            print(f"\nAssistant: {answer}\n")
            return

        print("Type your questions ('image <question>' to re-check the image, 'triage' for the "
              "urgency level, 'history' to see the conversation, 'quit' to exit):\n")
        while True:
            try:
                q = input("👤 You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                continue
            if q.lower() in ("quit", "exit", "done"):
                break
            if q.lower() == "history":
                print(history.format_for_display())
                continue
            if q.lower() == "triage":
                print(f"\n{triage_text or 'TRIAGE: no patient notes given, so no triage level.'}\n")
                continue
            force = q.lower().startswith("image ")
            if force:
                q = q[6:].strip()
            q, context = screen_question(q, context)
            try:
                answer, context = answer_turn(llm, q, history, context, image_path, vision, force)
                print(f"\n🤖 {answer}\n")
            except Exception as exc:
                print(f"\n⚠️ Could not get an answer ({str(exc)[:150]}). "
                      f"Your conversation is kept — please try again.\n")
    finally:
        # Always save, even after an error or Ctrl+C
        if save_path and len(history):
            history.save(save_path)
            print(f"Conversation saved to {save_path}")
