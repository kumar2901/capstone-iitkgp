# image_analyzer.py
import base64
import logging
from pathlib import Path

log = logging.getLogger(__name__)
SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

MEDICAL_VISION_PROMPT = (
    "You are a medical imaging assistant for educational purposes. "
    "Describe what you observe in this medical image. Note any visible structures, "
    "potential abnormalities, image quality, and imaging modality (X-ray, MRI, CT, etc.). "
    "Be descriptive but cautious — always state that findings should be verified by a radiologist."
)


def _load_image_b64(image_path: str) -> str:
    """Load an image file and return its base64-encoded bytes."""
    p = Path(image_path)
    if not p.is_file():
        raise SystemExit(f"Image not found: {image_path}")
    if p.suffix.lower() not in SUPPORTED_FORMATS:
        raise SystemExit(f"Unsupported format {p.suffix}. Use: {sorted(SUPPORTED_FORMATS)}")
    return base64.b64encode(p.read_bytes()).decode("utf-8")


def _detect_mime(path: str) -> str:
    """Return MIME type for the image."""
    ext = Path(path).suffix.lower()
    return {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "webp": "image/webp", "bmp": "image/bmp"}.get(ext.lstrip("."), "image/png")


def analyze_image_groq(image_path: str, question: str, model: str, api_key: str) -> str:
    """Analyze an image using Groq's vision API (Llama 4 Scout/Maverick).

    Sends the image as base64 in an OpenAI-compatible chat completion request.
    """
    from groq import Groq
    img_b64 = _load_image_b64(image_path)
    mime = _detect_mime(image_path)
    client = Groq(api_key=api_key)
    log.info("Analyzing image with Groq/%s ...", model)
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": f"{MEDICAL_VISION_PROMPT}\n\nUser question: {question}"},
                {"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{img_b64}"
                }},
            ],
        }],
        max_tokens=1024,
    )
    return response.choices[0].message.content


def analyze_image_ollama(image_path: str, question: str, model: str) -> str:
    """Analyze an image using Ollama's vision API (llava, bakllava, etc.).

    Sends the image as base64 in Ollama's native chat format.
    """
    import ollama
    img_b64 = _load_image_b64(image_path)
    log.info("Analyzing image with Ollama/%s ...", model)
    response = ollama.chat(model=model, messages=[{
        "role": "user",
        "content": f"{MEDICAL_VISION_PROMPT}\n\nUser question: {question}",
        "images": [img_b64],
    }])
    return response["message"]["content"]


def analyze_image(image_path: str, question: str = "Describe this medical image in detail.",
                  vision_provider: str = "groq", model: str | None = None,
                  api_key: str | None = None) -> str:
    """Analyze a medical image using the configured vision provider.

    Args:
        vision_provider: "groq" (default) or "ollama"
        model: override the default vision model
        api_key: required for Groq, not needed for Ollama
    """
    from config import DEFAULT_VISION_MODELS
    model = model or DEFAULT_VISION_MODELS[vision_provider]
    if vision_provider == "groq":
        if not api_key:
            raise SystemExit("Groq vision requires GROQ_API_KEY")
        return analyze_image_groq(image_path, question, model, api_key)
    elif vision_provider == "ollama":
        return analyze_image_ollama(image_path, question, model)
    else:
        raise ValueError(f"Unknown vision provider: {vision_provider}")
