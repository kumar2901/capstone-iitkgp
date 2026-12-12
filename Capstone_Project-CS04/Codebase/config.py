"""Configuration: provider/model defaults, vision-provider selection, disclaimer and API-key resolution."""
import os

DEFAULT_PROVIDER = "ollama"   # local by default; --provider groq/openai/huggingface switches to an API
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

# Text LLM (entity extraction + conversation) per provider
DEFAULT_MODELS = {
    "ollama":      {"text": "llama3.2:3b"},
    "groq":        {"text": "openai/gpt-oss-20b"},
    "openai":      {"text": "gpt-4o-mini"},
    "huggingface": {"text": "google/gemma-3-1b-it"},
}

# Vision LLM (image analysis) per vision provider
VISION_PROVIDERS = ["ollama", "groq", "openai"]
DEFAULT_VISION_MODELS = {
    "ollama": "llava",              # local multimodal model (ollama pull llava)
    "groq":   "qwen/qwen3.8-27b",   # 27B multimodal, vision-capable
    "openai": "gpt-4o",             # vision-capable (text uses gpt-4o-mini -> 2 distinct LLMs)
}

MEDICAL_DISCLAIMER = (
    "⚕️ DISCLAIMER: This is an AI tool for educational purposes only. "
    "It does NOT provide medical diagnosis. Always consult a qualified healthcare professional."
)

# Appended in code to every answer that does not already contain it (not left to the prompt)
ANSWER_DISCLAIMER = "⚕️ Educational information only — please consult a healthcare professional for proper diagnosis."

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN"}


def default_vision_provider(text_provider: str) -> str:
    """Vision provider used when --vision-provider is not given: same as the text provider
    if it supports images (ollama/groq/openai), otherwise local Ollama (e.g. for huggingface)."""
    return text_provider if text_provider in VISION_PROVIDERS else "ollama"


def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Return the API key: --api-key wins, else the provider's environment variable. Ollama needs none."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key
