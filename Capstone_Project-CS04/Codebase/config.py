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

# Specialised local models (Hugging Face Hub; downloaded once, run on CPU). Both are optional:
# without torch/open_clip/sentence-transformers the assistant falls back to the vision LLM only
# and to lexical TF-IDF retrieval. Behind a corporate proxy set HF_ENDPOINT to your HF mirror.
BIOMEDCLIP_MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
NOTE_ENCODER_MODEL = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
TAGGER_MODES = ["auto", "biomedclip", "none"]       # auto = use BiomedCLIP if it loads
ENCODER_MODES = ["auto", "biobert", "lexical"]      # auto = BioBERT if it loads, else TF-IDF
DEFAULT_TOP_K = 4                                   # note snippets retrieved per question
# Hub repos the two local models need (BiomedCLIP also loads its PubMedBERT tokenizer)
HF_REPOS = ["microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract", NOTE_ENCODER_MODEL]


def prefer_cached_models() -> bool:
    """Use the Hugging Face cache without network checks once every model is downloaded.

    Even with cached weights, the Hub client sends HEAD requests to huggingface.co to look for
    updates; on a blocked/slow network each one times out (~1 min of retries) before falling back
    to the cache. If all repos are cached and the user has not set HF_HUB_OFFLINE, offline mode
    is switched on. Must run before any huggingface_hub import. Returns True if offline was set.
    """
    if "HF_HUB_OFFLINE" in os.environ:          # explicit user choice wins (0 = always check online)
        return False
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    cached = all(os.path.isdir(os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots"))
                 for repo in HF_REPOS)
    if cached:
        os.environ["HF_HUB_OFFLINE"] = "1"
    return cached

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
