"""Configuration: provider/model defaults, frame-extraction settings and API-key resolution."""
import os

PROVIDERS = ["ollama", "groq", "openai"]
DEFAULT_PROVIDER = "ollama"   # local by default; --provider groq/openai switches to an API

# Vision LLM (frame description) and text LLM (commentary) per provider
DEFAULT_MODELS = {
    "ollama": {"vision": "llava",             "text": "llama3.2:3b"},
    "groq":   {"vision": "qwen/qwen3.8-27b",  "text": "openai/gpt-oss-20b"},
    "openai": {"vision": "gpt-4o",            "text": "gpt-4o-mini"},   # 2 distinct LLMs
}

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}

# Frame extraction defaults
DEFAULT_INTERVAL = 5.0          # seconds between interval-sampled frames
SCENE_CHANGE_THRESHOLD = 20.0   # mean abs grey-level difference (0-255) between consecutive frames.
                                # Measured on the sample clips: normal play 2-10, camera cuts 20-64.
MIN_SCENE_GAP = 1.0             # seconds; one key frame per cut (a cut can span 2-3 frames)
MIN_FRAMES = 4                  # short clips get at least this many evenly spaced frames
MAX_FRAMES = 20                 # cap on key frames per run (bounds vision API calls / rate limits)

# Supported video formats (compared case-insensitively)
SUPPORTED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Return the API key: --api-key wins, else the provider's environment variable. Ollama needs none."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV.get(provider, ""))
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV.get(provider, 'API_KEY')}")
    return key
