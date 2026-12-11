"""Image generation via Stability AI, OpenAI DALL-E, or HuggingFace Inference API."""
import io
import logging
import time

import requests
from PIL import Image

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stability AI (default — free tier, reachable on corporate networks)
# Sign up at https://platform.stability.ai/ for 25 free credits.
# ---------------------------------------------------------------------------
def _generate_stability(prompt: str, model: str, api_key: str) -> Image.Image:
    """Generate an image using Stability AI's REST API. Returns a PIL Image.

    model param is ignored (uses core generation endpoint).
    Docs: https://platform.stability.ai/docs/api-reference#tag/Generate
    """
    url = "https://api.stability.ai/v2beta/stable-image/generate/core"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "image/*",
    }
    # multipart form data (not JSON)
    data = {
        "prompt": prompt,
        "output_format": "png",
    }
    log.info("Generating image (Stability AI, model=%s)...", model)
    resp = requests.post(url, headers=headers, files={"none": ""}, data=data, timeout=120)
    if resp.status_code == 200:
        return Image.open(io.BytesIO(resp.content))
    # Error handling
    try:
        err = resp.json()
        msg = err.get("message", err.get("name", resp.text[:200]))
    except Exception:
        msg = resp.text[:200]
    raise RuntimeError(f"Stability AI error ({resp.status_code}): {msg}")


# ---------------------------------------------------------------------------
# OpenAI DALL-E (needs OpenAI key)
# ---------------------------------------------------------------------------
def _generate_openai(prompt: str, model: str, api_key: str) -> Image.Image:
    """Generate an image using OpenAI's DALL-E API. Returns a PIL Image."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    log.info("Generating image (model=%s)...", model)
    response = client.images.generate(model=model, prompt=prompt, n=1, size="1024x1024",
                                      response_format="url")
    image_url = response.data[0].url
    img_bytes = requests.get(image_url, timeout=60).content
    return Image.open(io.BytesIO(img_bytes))


# ---------------------------------------------------------------------------
# HuggingFace Inference API (blocked on some corporate networks)
# ---------------------------------------------------------------------------
def _generate_huggingface(prompt: str, model: str, hf_token: str,
                          retries: int = 3) -> Image.Image:
    """Generate an image using HuggingFace Inference API. Returns a PIL Image."""
    from huggingface_hub import InferenceClient
    client = InferenceClient(provider="hf-inference", token=hf_token, timeout=120)
    for attempt in range(1, retries + 1):
        log.info("Generating image (attempt %d/%d, model=%s)...", attempt, retries, model)
        try:
            return client.text_to_image(prompt, model=model)
        except Exception as exc:
            msg = str(exc)
            if "503" in msg or "loading" in msg.lower():
                log.warning("Model loading, waiting 30s...")
                time.sleep(30)
                continue
            if attempt == retries:
                raise
            log.warning("Attempt %d failed: %s", attempt, msg[:200])
            time.sleep(5)
    raise RuntimeError(f"Image generation failed after {retries} attempts")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_image(prompt: str, model: str, api_key: str,
                   image_provider: str = "stability",
                   retries: int = 3) -> Image.Image:
    """Generate one image using the chosen provider. Returns a PIL Image."""
    if image_provider == "stability":
        return _generate_stability(prompt, model, api_key)
    elif image_provider == "openai":
        return _generate_openai(prompt, model, api_key)
    elif image_provider == "huggingface":
        return _generate_huggingface(prompt, model, api_key, retries)
    else:
        raise ValueError(f"Unknown image provider: {image_provider}")


def generate_variants(prompt: str, model: str, api_key: str,
                      image_provider: str = "stability",
                      count: int = 1, retries: int = 3) -> list[Image.Image]:
    """Generate `count` candidate images."""
    return [generate_image(prompt, model, api_key, image_provider, retries)
            for _ in range(count)]
