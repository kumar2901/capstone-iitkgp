"""CS03 - Advertisement Creator Using Image Generation. Entry point.

Pipeline: ad text → prompt enhancer (text LLM) → image generator (OpenAI/Stability/FLUX) → compositor (Pillow) → PNG
"""
import argparse
import logging
from datetime import datetime
from pathlib import Path

from ad_formats import get_size
from config import (DEFAULT_IMAGE_MODELS, DEFAULT_IMAGE_PROVIDER, DEFAULT_MODELS,
                    DEFAULT_PROVIDER, IMAGE_PROVIDERS, PROVIDERS,
                    resolve_api_key, resolve_image_key)
from compositor import compose_ad
from image_generator import generate_variants
from llm_provider import get_llm, list_models
from prompt_enhancer import enhance_prompt

log = logging.getLogger("ad_creator")


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    ap = argparse.ArgumentParser(description="Advertisement Creator using Image Generation")
    ap.add_argument("--text", help="ad text / description (required unless --list-models)")
    ap.add_argument("--brand", default="", help="brand name (optional)")
    ap.add_argument("--style", default="modern",
                    help="visual style: modern, retro, minimal, luxury, playful (default: modern)")
    ap.add_argument("--format", dest="ad_format",
                    help="preset: instagram, facebook-banner, story")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--output", default="./output", help="output folder (default ./output)")
    ap.add_argument("--logo", help="path to logo image (PNG with transparency)")
    ap.add_argument("--template", help="path to template/background image")
    ap.add_argument("--variants", type=int, default=1,
                    help="number of candidate images (default 1)")
    # Image generation provider
    ap.add_argument("--image-provider", default=DEFAULT_IMAGE_PROVIDER,
                    choices=IMAGE_PROVIDERS,
                    help="image gen provider: openai (default, gpt-image-1/dall-e-3), stability (SDXL, API retired by Stability), huggingface (FLUX)")
    ap.add_argument("--image-model",
                    help="override image model (openai: gpt-image-1 | dall-e-3; stability: sdxl | sd1.6; huggingface: repo id)")
    ap.add_argument("--image-key", help="API key for image provider (or set env var)")
    # Text LLM provider (for prompt enhancement)
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS,
                    help="text LLM provider for prompt enhancement")
    ap.add_argument("--api-key", help="text LLM API key")
    ap.add_argument("--list-models", action="store_true",
                    help="print available text LLM models and exit")
    ap.add_argument("--raw-prompt", action="store_true",
                    help="skip LLM prompt enhancement; use --text as the image prompt directly")
    ap.add_argument("--text-position", default="bottom",
                    choices=["top", "center", "bottom"])
    ap.add_argument("--font-size", type=int, default=48)
    ap.add_argument("--retries", type=int, default=3)
    return ap.parse_args()


def main() -> None:
    """Run the ad creation pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()

    # --list-models: text LLM models
    if a.list_models:
        key = resolve_api_key(a.provider, a.api_key)
        print("\n".join(list_models(a.provider, key)))
        return

    if not a.text:
        raise SystemExit("--text is required")

    # Resolve image provider and key
    image_model = a.image_model or DEFAULT_IMAGE_MODELS[a.image_provider]
    image_key = resolve_image_key(a.image_provider, a.image_key)
    width, height = get_size(a.ad_format, a.width, a.height)
    log.info("image_provider=%s image_model=%s size=%dx%d",
             a.image_provider, image_model, width, height)

    # Step 1: Enhance prompt (text LLM) or use raw
    if a.raw_prompt:
        image_prompt = a.text
        log.info("Using raw prompt (no LLM enhancement)")
    else:
        text_key = resolve_api_key(a.provider, a.api_key)
        model_name = DEFAULT_MODELS[a.provider]["prompt"]
        log.info("Enhancing prompt with %s/%s ...", a.provider, model_name)
        text_llm = get_llm(a.provider, model_name, text_key)
        image_prompt = enhance_prompt(text_llm, a.text, a.brand, a.style)
        print(f"\nEnhanced prompt:\n{image_prompt}\n")

    # Step 2: Generate image(s)
    try:
        images = generate_variants(image_prompt, image_model, image_key,
                                   a.image_provider, a.variants, a.retries, size=(width, height))
    except Exception as exc:   # provider errors (quota, retired API, network) -> clear message, no traceback
        raise SystemExit(f"Image generation failed ({a.image_provider}/{image_model}): {exc}")

    # Step 3: Composite and save
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")   # unique per run, so earlier ads are kept
    tag = a.ad_format or f"{width}x{height}"
    for i, raw_img in enumerate(images):
        final = compose_ad(raw_img, width, height, a.text,
                           logo_path=a.logo, template_path=a.template,
                           text_position=a.text_position, font_size=a.font_size)
        name = f"ad_{tag}_{stamp}_{i+1:02d}.png"
        final.save(str(out_dir / name))
        log.info("Saved %s (%dx%d)", out_dir / name, final.width, final.height)
    log.info("Done: %d ad(s) in %s", len(images), out_dir)


if __name__ == "__main__":
    main()
