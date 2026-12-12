"""CS04 - Multimodal Medical Assistant. Entry point: parses CLI args and starts the conversation.

Pipeline: image -> vision LLM (description) ; patient text -> de-identify -> rule-based triage
-> text LLM (summary) ; all of it + user questions -> text LLM conversation with history.
"""
import argparse
import logging

from config import (DEFAULT_MODELS, DEFAULT_PROVIDER, DEFAULT_VISION_MODELS, PROVIDERS,
                    VISION_PROVIDERS, default_vision_provider, resolve_api_key)
from conversation import run_conversation
from llm_provider import get_llm, list_models

log = logging.getLogger("med_assistant")


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    ap = argparse.ArgumentParser(description="Multimodal Medical Assistant")
    ap.add_argument("--image", help="medical image file (.png/.jpg/.jpeg/.webp/.bmp or DICOM .dcm)")
    ap.add_argument("--text", help="patient notes/prescription text file (.txt)")
    ap.add_argument("--question", help="single question (non-interactive mode)")
    # Text LLM
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS,
                    help=f"LLM provider (default: {DEFAULT_PROVIDER})")
    ap.add_argument("--text-model", help="override text LLM model")
    ap.add_argument("--api-key", help="API key for the provider (or set its environment variable)")
    # Vision LLM
    ap.add_argument("--vision-provider", choices=VISION_PROVIDERS,
                    help="vision provider (default: same as --provider; huggingface -> ollama)")
    ap.add_argument("--vision-model", help="override vision model")
    ap.add_argument("--vision-key", help="API key for vision if it differs from --provider's key")
    ap.add_argument("--enhance", action="store_true",
                    help="CLAHE contrast enhancement (OpenCV) before the vision model sees the image")
    # Other
    ap.add_argument("--list-models", action="store_true", help="print model IDs for groq/openai and exit")
    ap.add_argument("--save-chat", help="save conversation to JSON file")
    return ap.parse_args()


def main() -> None:
    """Resolve providers/models/keys, then run the vision + text conversation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models:
        print("\n".join(list_models(a.provider, key)))
        return
    if not a.image and not a.text:
        raise SystemExit("Provide --image and/or --text (at least one)")

    # Text LLM
    text_model = a.text_model or DEFAULT_MODELS[a.provider]["text"]
    log.info("text_llm=%s/%s", a.provider, text_model)
    text_llm = get_llm(a.provider, text_model, key)

    # Vision LLM: follows --provider unless overridden
    vision_provider = a.vision_provider or default_vision_provider(a.provider)
    if vision_provider == a.provider:
        vision_key = a.vision_key or key            # reuse the same key
    else:
        vision_key = a.vision_key or resolve_api_key(vision_provider, None)
    vision_model = a.vision_model or DEFAULT_VISION_MODELS[vision_provider]
    log.info("vision=%s/%s", vision_provider, vision_model)

    run_conversation(text_llm, a.image, a.text,
                     vision_provider=vision_provider, vision_model=vision_model,
                     vision_key=vision_key, enhance=a.enhance,
                     single_question=a.question, save_path=a.save_chat)


if __name__ == "__main__":
    main()
