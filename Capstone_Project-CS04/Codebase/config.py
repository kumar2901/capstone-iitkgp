import os

DEFAULT_PROVIDER = "groq"   # text LLM default
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

DEFAULT_MODELS = {
    "ollama":      {"text": "llama3.2:3b"},
    "groq":        {"text": "openai/gpt-oss-20b"},
    "openai":      {"text": "gpt-4o-mini"},
    "huggingface": {"text": "google/gemma-3-1b-it"},
}

# Vision providers and their default models
VISION_PROVIDERS = ["groq", "ollama"]
DEFAULT_VISION_PROVIDER = "groq"
DEFAULT_VISION_MODELS = {
    "groq":   "qwen/qwen3.8-27b",  # 27B multimodal, vision-capable, no terms acceptance needed
    "ollama": "llava",
}

MEDICAL_DISCLAIMER = (
    "⚕️ DISCLAIMER: This is an AI tool for educational purposes only. "
    "It does NOT provide medical diagnosis. Always consult a qualified healthcare professional."
)

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN"}

def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Resolve text LLM key."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key
