"""Configuration: provider/model defaults and API-key resolution (no secrets stored in code)."""
import os

DEFAULT_PROVIDER = "ollama"
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

# Max characters of source text sent to the (small) extraction model.
MAX_INPUT_CHARS = 10000

# NOTE: verify names against each provider's current model list; they change.
# "extract" stage = Gemma (structured extraction / JD parsing)
# "tailor"  stage = Llama (rewriting / refinement)
DEFAULT_MODELS = {
    "ollama":      {"extract": "gemma3:1b",            "tailor": "llama3.2:3b"},
    # Groq: smaller model for extraction, larger for tailoring/rewriting.
    "groq":        {"extract": "openai/gpt-oss-20b",   "tailor": "openai/gpt-oss-120b"},
    "openai":      {"extract": "gpt-4o-mini",          "tailor": "gpt-4o"},       # 2 distinct LLMs
    "huggingface": {"extract": "google/gemma-3-1b-it", "tailor": "meta-llama/Llama-3.2-3B-Instruct"},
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
