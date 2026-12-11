import argparse, logging
from config import (DEFAULT_MODELS, DEFAULT_PROVIDER, DEFAULT_VISION_MODELS,
                    DEFAULT_VISION_PROVIDER, PROVIDERS, VISION_PROVIDERS, resolve_api_key)
from llm_provider import get_llm, list_models
from conversation import run_conversation

log = logging.getLogger("med_assistant")

def parse_args():
    ap = argparse.ArgumentParser(description="Multimodal Medical Assistant")
    ap.add_argument("--image", help="medical image file (.png/.jpg)")
    ap.add_argument("--text", help="patient notes/prescription text file (.txt)")
    ap.add_argument("--question", help="single question (non-interactive mode)")
    # Text LLM
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS,
                    help="text LLM provider (default: groq)")
    ap.add_argument("--text-model", help="override text LLM model")
    ap.add_argument("--api-key", help="text LLM API key")
    # Vision model
    ap.add_argument("--vision-provider", default=DEFAULT_VISION_PROVIDER,
                    choices=VISION_PROVIDERS,
                    help="vision provider: groq (default, API) or ollama (local)")
    ap.add_argument("--vision-model", help="override vision model")
    ap.add_argument("--vision-key", help="API key for vision (Groq uses GROQ_API_KEY)")
    # Other
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--save-chat", help="save conversation to JSON file")
    return ap.parse_args()

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models:
        print("\n".join(list_models(a.provider, key))); return
    if not a.image and not a.text:
        raise SystemExit("Provide --image and/or --text (at least one)")
    # Text LLM
    models = DEFAULT_MODELS[a.provider]
    text_model = a.text_model or models["text"]
    log.info("text_llm=%s/%s", a.provider, text_model)
    text_llm = get_llm(a.provider, text_model, key)
    # Vision key (Groq vision reuses GROQ_API_KEY; Ollama needs none)
    vision_key = a.vision_key or key  # reuse text LLM key for Groq vision
    vision_model = a.vision_model or DEFAULT_VISION_MODELS[a.vision_provider]
    log.info("vision=%s/%s", a.vision_provider, vision_model)
    run_conversation(text_llm, a.image, a.text,
                     vision_provider=a.vision_provider, vision_model=vision_model,
                     vision_key=vision_key,
                     single_question=a.question, save_path=a.save_chat)

if __name__ == "__main__":
    main()
