"""Image generation via OpenAI (gpt-image-1 / DALL-E, default), Stability AI, or HuggingFace Inference API."""
import base64
import io
import logging
import time

import requests
from PIL import Image

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stability AI (optional). Uses the v1 REST API: the v2beta "stable-image" endpoints
# (core / ultra / sd3) were retired by Stability and now return 410 endpoint_sunset.
# Sign up at https://platform.stability.ai/ for free trial credits.
# ---------------------------------------------------------------------------
STABILITY_V1 = "https://api.stability.ai/v1/generation/{engine}/text-to-image"
STABILITY_ENGINES = {
    "sdxl": "stable-diffusion-xl-1024-v1-0",    # default: SDXL 1.0
    "sd1.6": "stable-diffusion-v1-6",
}
# Output sizes accepted by SDXL (width, height); the one closest to the ad's aspect ratio is used
SDXL_SIZES = [(1024, 1024), (1152, 896), (1216, 832), (1344, 768), (1536, 640),
              (640, 1536), (768, 1344), (832, 1216), (896, 1152)]


def _closest_sdxl_size(size: tuple[int, int] | None) -> tuple[int, int]:
    """Pick the SDXL size whose aspect ratio is nearest the target ad size (less cropping later)."""
    if not size:
        return 1024, 1024
    target = size[0] / size[1]
    return min(SDXL_SIZES, key=lambda wh: abs(wh[0] / wh[1] - target))


def _generate_stability(prompt: str, model: str, api_key: str,
                        size: tuple[int, int] | None = None) -> Image.Image:
    """Generate an image with Stability AI's v1 text-to-image API. Returns a PIL Image.

    `model`: "sdxl" (default), "sd1.6", or a full Stability engine id.
    """
    engine = STABILITY_ENGINES.get(model, model)
    width, height = _closest_sdxl_size(size) if "xl" in engine else (512, 512)
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "image/png",
               "Content-Type": "application/json"}
    body = {"text_prompts": [{"text": prompt[:2000], "weight": 1}],
            "cfg_scale": 7, "steps": 30, "samples": 1, "width": width, "height": height}
    log.info("Generating image (Stability AI, engine=%s, %dx%d)...", engine, width, height)
    resp = requests.post(STABILITY_V1.format(engine=engine), headers=headers, json=body, timeout=120)
    if resp.status_code == 200:
        return Image.open(io.BytesIO(resp.content))
    try:
        err = resp.json()
        msg = err.get("message", err.get("name", resp.text[:200]))
    except Exception:
        msg = resp.text[:200]
    hint = ""
    if resp.status_code in (410, 503):
        hint = " -> Stability image API unavailable (retired); use --image-provider openai (default)."
    elif resp.status_code in (401, 403):
        hint = " -> check STABILITY_API_KEY / --image-key."
    elif resp.status_code == 402:
        hint = " -> out of Stability credits."
    raise RuntimeError(f"Stability AI error ({resp.status_code}): {msg}{hint}")


# ---------------------------------------------------------------------------
# OpenAI image generation (gpt-image-1 default, dall-e-3 also accepted; needs OpenAI key)
# ---------------------------------------------------------------------------
# Sizes each model family accepts: (square, landscape, portrait)
OPENAI_SIZES = {"gpt-image": ("1024x1024", "1536x1024", "1024x1536"),
                "dall-e": ("1024x1024", "1792x1024", "1024x1792")}


def _openai_size(model: str, size: tuple[int, int] | None) -> str:
    """Pick the supported OpenAI size whose orientation matches the target ad size."""
    square, landscape, portrait = OPENAI_SIZES["dall-e" if model.startswith("dall-e") else "gpt-image"]
    if not size:
        return square
    ratio = size[0] / size[1]
    return landscape if ratio > 1.2 else portrait if ratio < 0.83 else square


def _generate_openai(prompt: str, model: str, api_key: str,
                     size: tuple[int, int] | None = None) -> Image.Image:
    """Generate an image with OpenAI's Images API. Returns a PIL Image.

    `response_format` is not sent: newer models reject it and always return base64,
    so both base64 and URL responses are handled.
    """
    from openai import NotFoundError, OpenAI, PermissionDeniedError, RateLimitError
    client = OpenAI(api_key=api_key)
    api_size = _openai_size(model, size)
    log.info("Generating image (OpenAI, model=%s, %s)...", model, api_size)
    try:
        response = client.images.generate(model=model, prompt=prompt[:4000], n=1, size=api_size)
    except (PermissionDeniedError, NotFoundError) as exc:
        # gpt-image models need a verified OpenAI organisation; fall back to dall-e-3
        if model.startswith("dall-e"):
            raise
        log.warning("%s not available for this key (%s); falling back to dall-e-3", model, str(exc)[:120])
        return _generate_openai(prompt, "dall-e-3", api_key, size)
    except RateLimitError as exc:
        msg = str(exc)
        if "credit" in msg.lower() or "quota" in msg.lower():
            raise RuntimeError("OpenAI account has no credits/quota left (HTTP 429). Add credits at "
                               "platform.openai.com -> Settings -> Billing, or use another "
                               "--image-provider.") from None
        raise
    item = response.data[0]
    if getattr(item, "b64_json", None):
        return Image.open(io.BytesIO(base64.b64decode(item.b64_json)))
    if getattr(item, "url", None):
        return Image.open(io.BytesIO(requests.get(item.url, timeout=60).content))
    raise RuntimeError("OpenAI returned no image data")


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
                   image_provider: str = "openai",
                   retries: int = 3, size: tuple[int, int] | None = None) -> Image.Image:
    """Generate one image using the chosen provider. Returns a PIL Image.

    `size` is the final ad size; Stability uses it to pick the closest supported aspect ratio.
    """
    if image_provider == "stability":
        return _generate_stability(prompt, model, api_key, size)
    elif image_provider == "openai":
        return _generate_openai(prompt, model, api_key, size)
    elif image_provider == "huggingface":
        return _generate_huggingface(prompt, model, api_key, retries)
    else:
        raise ValueError(f"Unknown image provider: {image_provider}")


def generate_variants(prompt: str, model: str, api_key: str,
                      image_provider: str = "openai",
                      count: int = 1, retries: int = 3,
                      size: tuple[int, int] | None = None) -> list[Image.Image]:
    """Generate `count` candidate images."""
    return [generate_image(prompt, model, api_key, image_provider, retries, size)
            for _ in range(count)]
