"""Vision stage: describe a medical image with a multimodal LLM (Ollama, Groq or OpenAI)."""
import base64
import io
import logging
from pathlib import Path

from PIL import Image

from medical_image import load_image

log = logging.getLogger(__name__)

MEDICAL_VISION_PROMPT = (
    "You are a medical imaging assistant for educational purposes. You are given ONE single image "
    "(not a series). If you perceive several crops or tiles, they are parts of this same image: "
    "describe the whole image once and never refer to 'image 2', 'cropped views' or multiple views.\n"
    "Describe it in this order:\n"
    "1) Modality and view (e.g. frontal chest X-ray, axial brain MRI) and apparent patient age group.\n"
    "2) Systematic review of the main structures. For a chest X-ray: right vs left lung fields "
    "(an 'R' marker shows the patient's right side), any opacity/consolidation and where, heart size, "
    "diaphragm, bones. For other images: the main anatomy and any focal lesion.\n"
    "3) Possible abnormalities, each with a confidence: clear / possible / uncertain.\n"
    "4) Image quality.\n"
    "Only report a finding (e.g. a fracture or mass) if it is clearly visible; otherwise say it is "
    "not clearly seen. Do not invent views, measurements or history. Findings must be verified by a radiologist."
)

MAX_SIDE = 768    # long side sent to the vision model; larger images get split into tiles that
                  # the model misreads as separate 'cropped views' (seen at 1106 and 1024 px)
MIN_SIDE = 448    # very small images (e.g. the 180x218 MRI) are upscaled so details are visible


def _prepare_image(image_path: str, enhance: bool = False) -> tuple[str, str]:
    """Load the image (any supported format incl. DICOM), resize it to a vision-friendly size
    and return (base64 JPEG text, de-identified DICOM header note or '').

    Grayscale X-rays and odd sizes are normalised so every provider gets one reasonably sized image.
    """
    img, header_note = load_image(image_path, enhance)
    long_side, short_side = max(img.size), min(img.size)
    if long_side > MAX_SIDE:
        scale = MAX_SIDE / long_side
    else:
        scale = max(MIN_SIDE / short_side, 1.0)
    if scale != 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    log.info("Image %s prepared at %dx%d", Path(image_path).name, img.width, img.height)
    return base64.b64encode(buf.getvalue()).decode("utf-8"), header_note


def _prompt_text(question: str, header_note: str) -> str:
    """Vision prompt + optional DICOM header facts + the user's question."""
    header = f"\n\nDICOM header (de-identified): {header_note}" if header_note else ""
    return f"{MEDICAL_VISION_PROMPT}{header}\n\nUser question: {question}"


def _vision_messages(image_path: str, question: str, enhance: bool = False) -> list[dict]:
    """Build an OpenAI-compatible chat message with the prompt and the base64 image."""
    image_b64, header_note = _prepare_image(image_path, enhance)
    return [{"role": "user", "content": [
        {"type": "text", "text": _prompt_text(question, header_note)},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]}]


def analyze_image_groq(image_path: str, question: str, model: str, api_key: str, enhance: bool = False) -> str:
    """Analyse an image with Groq's vision API (OpenAI-compatible chat completion)."""
    from groq import Groq
    log.info("Analyzing image with Groq/%s ...", model)
    response = Groq(api_key=api_key, max_retries=6).chat.completions.create(
        model=model, messages=_vision_messages(image_path, question, enhance), max_tokens=1024)
    return response.choices[0].message.content


def analyze_image_openai(image_path: str, question: str, model: str, api_key: str, enhance: bool = False) -> str:
    """Analyse an image with OpenAI's vision-capable chat models (default gpt-4o)."""
    from openai import OpenAI
    log.info("Analyzing image with OpenAI/%s ...", model)
    response = OpenAI(api_key=api_key).chat.completions.create(
        model=model, messages=_vision_messages(image_path, question, enhance), max_tokens=1024)
    return response.choices[0].message.content


def analyze_image_ollama(image_path: str, question: str, model: str, enhance: bool = False) -> str:
    """Analyse an image with a local Ollama vision model (llava, bakllava, ...)."""
    import ollama
    log.info("Analyzing image with Ollama/%s ...", model)
    image_b64, header_note = _prepare_image(image_path, enhance)
    response = ollama.chat(model=model, messages=[{
        "role": "user",
        "content": _prompt_text(question, header_note),
        "images": [image_b64],
    }])
    return response["message"]["content"]


def analyze_image(image_path: str, question: str = "Describe this medical image in detail.",
                  vision_provider: str = "ollama", model: str | None = None,
                  api_key: str | None = None, enhance: bool = False) -> str:
    """Analyse a medical image with the chosen vision provider.

    Args:
        vision_provider: "ollama" (default, local), "groq" or "openai"
        model: override the provider's default vision model
        api_key: required for groq/openai, not used for ollama
        enhance: apply CLAHE contrast enhancement (OpenCV) before sending the image
    """
    from config import DEFAULT_VISION_MODELS
    model = model or DEFAULT_VISION_MODELS[vision_provider]
    if vision_provider == "ollama":
        return analyze_image_ollama(image_path, question, model, enhance)
    if not api_key:
        raise SystemExit(f"{vision_provider} vision requires an API key (--vision-key or env var)")
    if vision_provider == "groq":
        return analyze_image_groq(image_path, question, model, api_key, enhance)
    if vision_provider == "openai":
        return analyze_image_openai(image_path, question, model, api_key, enhance)
    raise ValueError(f"Unknown vision provider: {vision_provider}")
