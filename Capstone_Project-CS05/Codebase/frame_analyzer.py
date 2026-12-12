"""Vision stage: describe each key frame with a multimodal LLM (Ollama, Groq or OpenAI)."""
import base64
import logging
import re
import time

log = logging.getLogger(__name__)

SPORTS_VISION_PROMPT = (
    "You are a sports video analyst. Describe what you see in this single frame from a sports video.\n"
    "Include:\n"
    "- Sport being played\n"
    "- Key action happening (shot, pass, tackle, celebration, etc.)\n"
    "- Player positions and movements\n"
    "- Score or scoreboard if visible\n"
    "- Any notable event (goal, foul, substitution, etc.)\n"
    "Be concise (2-3 sentences). Describe ONLY what is visible, do not invent details."
)


def _openai_style_messages(b64: str) -> list[dict]:
    """OpenAI-compatible chat message with the prompt and a base64 JPEG (used by Groq and OpenAI)."""
    return [{"role": "user", "content": [
        {"type": "text", "text": SPORTS_VISION_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}]


def analyze_frame(frame_bytes: bytes, provider: str, model: str, api_key: str | None) -> str:
    """Send one frame (JPEG bytes) to the provider's vision model and return a scene description."""
    b64 = base64.b64encode(frame_bytes).decode("utf-8")
    if provider == "ollama":
        import ollama
        response = ollama.chat(model=model, messages=[{
            "role": "user", "content": SPORTS_VISION_PROMPT, "images": [b64]}])
        return response["message"]["content"].strip()
    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=api_key, max_retries=6)   # waits for retry-after on 429
    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    else:
        raise ValueError(f"Unknown vision provider: {provider}")
    response = client.chat.completions.create(
        model=model, messages=_openai_style_messages(b64), max_tokens=512)
    text = response.choices[0].message.content or ""
    # Reasoning models may prepend <think>...</think>; keep only the description
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _with_retry(fn, attempts: int = 3, base_delay: float = 2.0):
    """Call fn(); on an API/network error (e.g. 429 rate limit) wait 2 s, 4 s, ... and retry."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # provider SDKs raise different error types
            if attempt == attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("Vision call failed (%s); retry %d/%d in %.0fs",
                        str(e)[:80], attempt, attempts - 1, delay)
            time.sleep(delay)


def analyze_frames(frames: list, provider: str, model: str, api_key: str | None) -> list[dict]:
    """Analyse all key frames. Returns [{"time": float, "time_str": str, "description": str}].

    Each call is retried with back-off; a frame that still fails is logged and recorded,
    so the rest of the video still gets commentary.
    """
    from frame_extractor import format_timestamp, frame_to_jpeg_bytes
    results = []
    for i, (ts, frame) in enumerate(frames):
        log.info("Analyzing frame %d/%d (%.1fs) with %s/%s ...", i + 1, len(frames), ts, provider, model)
        try:
            jpeg = frame_to_jpeg_bytes(frame)
            desc = _with_retry(lambda: analyze_frame(jpeg, provider, model, api_key))
            results.append({"time": ts, "time_str": format_timestamp(ts), "description": desc})
        except Exception as e:
            log.warning("Frame at %.1fs failed: %s", ts, str(e)[:100])
            results.append({"time": ts, "time_str": format_timestamp(ts),
                            "description": f"[Frame analysis failed: {str(e)[:50]}]"})
    return results
