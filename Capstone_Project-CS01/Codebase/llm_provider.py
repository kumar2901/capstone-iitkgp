"""Single factory that returns a LangChain chat model for any supported provider."""
from langchain_core.language_models.chat_models import BaseChatModel


# Groq free tier has low per-minute token limits; the SDK waits for the server's retry-after
# on 429 before retrying, so a few extra retries turn rate-limit errors into short pauses.
GROQ_MAX_RETRIES = 6


def get_llm(provider: str, model: str, api_key: str | None, temperature: float = 0.2) -> BaseChatModel:
    """Build a chat model for `provider` (ollama | groq | openai | huggingface).

    Imports are lazy so an unused provider package never needs to load.
    Every LLM call in this project returns JSON, so JSON mode is enabled where supported.
    """
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        # num_ctx: Ollama's default context is small; CVs need more. format="json" helps small models.
        return ChatOllama(model=model, temperature=temperature, num_ctx=8192, format="json")
    if provider == "groq":
        from langchain_groq import ChatGroq
        # Reasoning models (gpt-oss-*) emit <think> blocks that consume tokens.
        # max_tokens must be large enough for thinking + full JSON output.
        return ChatGroq(model=model, temperature=temperature, api_key=api_key, max_retries=GROQ_MAX_RETRIES, max_tokens=4096)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
    if provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        endpoint = HuggingFaceEndpoint(repo_id=model, task="text-generation",
                                       huggingfacehub_api_token=api_key,
                                       temperature=max(temperature, 0.01),
                                       max_new_tokens=1024)
        return ChatHuggingFace(llm=endpoint)
    raise ValueError(f"Unknown provider: {provider}")


def list_models(provider: str, api_key: str | None) -> list[str]:
    """Return model IDs the given key can actually use (groq / openai only)."""
    if provider == "groq":
        from groq import Groq
        return sorted(m.id for m in Groq(api_key=api_key).models.list().data)
    if provider == "openai":
        from openai import OpenAI
        return sorted(m.id for m in OpenAI(api_key=api_key).models.list().data)
    raise SystemExit("--list-models supports groq and openai. For Ollama run: ollama list")
