"""Configuration: provider/model defaults, API key resolution, image provider settings."""
import os

DEFAULT_PROVIDER = "ollama"
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

# Text LLM models (for prompt enhancement only)
DEFAULT_MODELS = {
    "ollama":      {"prompt": "gemma3:1b"},
    "groq":        {"prompt": "openai/gpt-oss-20b"},
    "openai":      {"prompt": "gpt-4o-mini"},
    "huggingface": {"prompt": "google/gemma-3-1b-it"},
}

# Image generation providers and defaults
IMAGE_PROVIDERS = ["stability", "openai", "huggingface"]
DEFAULT_IMAGE_PROVIDER = "stability"  # Stability AI (free tier, reachable on corporate networks)
DEFAULT_IMAGE_MODELS = {
    "stability": "stable-diffusion",                   # Stability AI core endpoint
    "openai": "dall-e-3",                              # via OpenAI API
    "huggingface": "black-forest-labs/FLUX.1-schnell",  # via HF Inference API
}

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN",
           "stability": "STABILITY_API_KEY"}
IMAGE_KEY_ENV = {"stability": "STABILITY_API_KEY", "openai": "OPENAI_API_KEY",
                 "huggingface": "HUGGINGFACEHUB_API_TOKEN"}


def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Resolve text LLM key. --api-key wins, else environment variable. Ollama needs none."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key


def resolve_image_key(image_provider: str, cli_key: str | None = None) -> str:
    """Resolve the API key for the image generation provider."""
    env_var = IMAGE_KEY_ENV.get(image_provider, "")
    key = cli_key or os.environ.get(env_var)
    if not key:
        hints = {
            "stability": "Get 25 free credits at https://platform.stability.ai/",
            "openai": "DALL-E uses your OpenAI key.",
            "huggingface": "Get a free token at https://huggingface.co/settings/tokens",
        }
        raise SystemExit(f"Missing image key: export {env_var}\n{hints.get(image_provider, '')}")
    return key
