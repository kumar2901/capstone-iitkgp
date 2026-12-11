import os

PROVIDERS = ["groq", "ollama", "openai"]
DEFAULT_PROVIDER = "groq"

DEFAULT_MODELS = {
    "groq":   {"vision": "qwen/qwen3.8-27b",    "text": "openai/gpt-oss-20b"},
    "ollama": {"vision": "llava",                "text": "llama3.2:3b"},
    "openai": {"vision": "gpt-4o-mini",          "text": "gpt-4o-mini"},
}

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}

# Frame extraction defaults
DEFAULT_INTERVAL = 5       # seconds between frames
SCENE_CHANGE_THRESHOLD = 30.0  # mean absolute difference threshold

# Supported video formats
SUPPORTED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV.get(provider, ""))
    if not key:
        raise SystemExit(f"Missing key: export {KEY_ENV.get(provider, 'API_KEY')}")
    return key
