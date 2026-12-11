"""Configuration: provider/model defaults and API-key resolution (no secrets stored in code)."""
import os

DEFAULT_PROVIDER = "ollama"
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

# Max characters of source text sent to the extraction model.
# CVs are capped at 6000; JDs can be longer (the parser truncates separately).
MAX_INPUT_CHARS = 6000
MAX_JD_CHARS = 10000

DEFAULT_MODELS = {
    "ollama":      {"extract": "gemma3:1b",            "score": "llama3.2:3b"},
    "groq":        {"extract": "openai/gpt-oss-20b",    "score": "openai/gpt-oss-120b"},
    "openai":      {"extract": "gpt-4o-mini",          "score": "gpt-4o-mini"},
    "huggingface": {"extract": "google/gemma-3-1b-it", "score": "meta-llama/Llama-3.2-3B-Instruct"},
}

# Environment variable that holds the key for each provider.
KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN"}


def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Return the API key: --api-key wins, else the environment variable. Ollama needs none."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key
