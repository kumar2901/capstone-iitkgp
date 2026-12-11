import logging
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from chat_history import ChatHistory
from config import MEDICAL_DISCLAIMER
from image_analyzer import analyze_image
from prompts import CONVERSATION_SYSTEM
from text_processor import process_patient_text

log = logging.getLogger(__name__)

def build_context(image_desc: str | None, text_summary: str | None) -> str:
    parts = []
    if image_desc:
        parts.append(f"IMAGE ANALYSIS:\n{image_desc}")
    if text_summary:
        parts.append(f"PATIENT INFORMATION:\n{text_summary}")
    if not parts:
        parts.append("No image or patient text provided. Answer general medical questions only.")
    return "\n\n".join(parts)

def _history_to_messages(system_prompt: str, history: ChatHistory):
    msgs = [SystemMessage(content=system_prompt)]
    for m in history.get_messages():
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
    return msgs

def ask(llm, question: str, history: ChatHistory, context: str) -> str:
    """Send a question to the text LLM with conversation history and context."""
    system_prompt = CONVERSATION_SYSTEM.format(context=context)
    history.add("user", question)
    messages = _history_to_messages(system_prompt, history)
    response = llm.invoke(messages)
    answer = response.content
    history.add("assistant", answer)
    return answer

def run_conversation(llm, image_path: str | None, text_path: str | None,
                     vision_provider: str = "groq", vision_model: str | None = None,
                     vision_key: str | None = None,
                     single_question: str | None = None, save_path: str | None = None):
    """Run the interactive medical conversation loop.

    1) Analyse image (if provided) with the vision model (Groq or Ollama)
    2) Process patient text (if provided) with the text LLM
    3) Enter interactive chat (or answer single_question and exit)
    """
    history = ChatHistory()
    print(f"\n{MEDICAL_DISCLAIMER}\n")

    # Phase A: Analyse image
    image_desc = None
    if image_path:
        print("Analysing image...")
        image_desc = analyze_image(image_path, vision_provider=vision_provider,
                                   model=vision_model, api_key=vision_key)
        print(f"\n📋 Image analysis:\n{image_desc}\n")

    # Phase B: Process patient text
    text_summary = None
    if text_path:
        from pathlib import Path
        raw = Path(text_path).read_text(encoding="utf-8", errors="ignore")
        print("Processing patient information...")
        text_summary = process_patient_text(llm, raw)
        print(f"\n📋 Patient summary:\n{text_summary}\n")

    context = build_context(image_desc, text_summary)

    # Phase C: Conversation
    if single_question:
        answer = ask(llm, single_question, history, context)
        print(f"\n🤖 {answer}\n")
    else:
        print("Type your questions (type 'quit' to exit, 'history' to see conversation):\n")
        while True:
            try:
                q = input("👤 You: ").strip()
            except EOFError:
                break
            if not q:
                continue
            if q.lower() in ("quit", "exit", "done"):
                break
            if q.lower() == "history":
                print(history.format_for_display())
                continue
            answer = ask(llm, q, history, context)
            print(f"\n🤖 {answer}\n")

    if save_path:
        history.save(save_path)
        print(f"Conversation saved to {save_path}")
