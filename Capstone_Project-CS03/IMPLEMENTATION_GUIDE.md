# CS03 — Advertisement Creator Using Image Generation: Implementation Guide

You write the code; this guide gives concepts, file layout, key snippets, and checkpoints.
Add docstrings/comments to every function (rule 8c).

---

## 0. Scope (confirmed decisions)

| Topic | Decision |
|-------|----------|
| Structure | Flat `Codebase/`, only `.py` + `execution.txt`, CLI only, no GUI |
| Two LLMs | **LLM 1 (text):** Groq/Ollama/OpenAI — enhances user's ad text into a detailed image prompt. **LLM 2 (image):** HuggingFace Inference API — generates the image (FLUX/SD). |
| Image generation | HuggingFace Inference API only (no local GPU needed) |
| Compositing | Pillow: text overlay, logo, background/template compositing |
| Ad formats | 3 presets (instagram 1080×1080, facebook-banner 1200×628, story 1080×1920) + custom `--width`/`--height` |
| Input | Ad text (required) + optional: brand name, style, logo image, template/background image |
| Output | Final ad images as PNG in `--output` folder |
| Env | pip + venv, Python 3.12+ |
| Keys | `HUGGINGFACEHUB_API_TOKEN` for image gen (always needed); text LLM key depends on `--provider` |

### Why this approach satisfies rule 5 ("at least two LLMs")

| Model | Type | Role | Justification |
|-------|------|------|---------------|
| Groq `openai/gpt-oss-20b` or Ollama `gemma3:1b` | Text LLM | Takes short ad text ("50% Off Summer Sale") and generates a detailed, high-quality image-generation prompt | LLMs understand advertising language, brand tone, visual composition concepts |
| HF `black-forest-labs/FLUX.1-schnell` | Diffusion model | Generates the visual image from the enhanced prompt | FLUX.1-schnell is a leading open-source text-to-image model, free on HF Inference API |

The brief lists Stable Diffusion, FLUX 1, Hydream as "required models." We use FLUX.1-schnell (default)
with SD as a `--image-model` option. HiDream is not on HF Inference API's free tier, so mention it in the
report as "considered but unavailable on the free hosted API" (rule 8j).

---

## 1. How CS03 differs from CS01/CS02

| Aspect | CS01/CS02 | CS03 |
|--------|-----------|------|
| Core output | Text (CV, ranked list) | Image file (PNG) |
| LLM role | Extract/score/rewrite text | Enhance a prompt (text→text), then generate image (text→image) |
| Second model | Same type (text LLM) | Different type (diffusion model via API) |
| Post-processing | python-docx / reportlab | Pillow (resize, text overlay, logo composite) |
| Provider pattern | Reusable for text LLM only | Text LLM provider (Ollama/Groq/OpenAI) + image API (always HuggingFace) |

What you can copy from CS01: `config.py` (adapt), `llm_provider.py`, `llm_utils.py`. Not `document_loader.py` (no PDF/DOCX input here).

---

## 2. Pipeline overview

```
User input                           Text LLM                    Image model (HF API)
──────────                           ────────                    ────────────────────
--text "50% Off Sale"     ──►  prompt_enhancer (Gemma/Groq) ──► enhanced prompt
--brand "ShopMax"                "A vibrant retail ad...         │
--style modern                   50% off, modern flat            │
                                 design, bold typography..."     │
                                                                 ▼
                                                        image_generator (FLUX.1)
                                                                 │
                                                            raw image
                                                                 │
                                                                 ▼
                                                        compositor (Pillow)
                                                         ├── resize to format
                                                         ├── text overlay (ad text)
                                                         ├── logo overlay (optional)
                                                         └── template/bg merge (optional)
                                                                 │
                                                                 ▼
                                                        output/ad_001.png
```

---

## 3. File layout (flat, rule 8e)

```
Capstone_Project-CS03/
  README.md  requirements.txt  IMPLEMENTATION_GUIDE.md  .gitignore
  tests/                      # not submitted
  Codebase/
    main.py            # CLI entry: argparse + orchestration
    config.py          # provider/model defaults, key resolution, format presets
    llm_provider.py    # get_llm() factory for text LLM (from CS01)
    llm_utils.py       # structured_call with retry (from CS01, simplified)
    prompt_enhancer.py # ad text → detailed image prompt (text LLM)
    image_generator.py # enhanced prompt → raw image (HF Inference API)
    compositor.py      # resize, text overlay, logo, template compositing (Pillow)
    ad_formats.py      # preset sizes and their configs
    execution.txt      # already created
  Report/              # final PDF
```

---

## 4. Phases (build in this order)

| Phase | Files | Checkpoint |
|-------|-------|-----------|
| 1 Setup | venv, install, HF token | `python -c "import PIL, requests"` works |
| 2 Config + LLM provider | `config.py`, `llm_provider.py` | `get_llm("ollama",...)` answers a prompt |
| 3 Ad formats | `ad_formats.py` | Print preset sizes |
| 4 Image generation (HF API) | `image_generator.py` | A test prompt saves a PNG |
| 5 Prompt enhancement | `prompt_enhancer.py` | Short text → detailed prompt |
| 6 Compositor | `compositor.py` | Resize + text overlay + logo produces a PNG |
| 7 CLI | `main.py` | `execution.txt` commands work |
| 8 Tests + Report | `tests/`, `Report/` | pytest green, PDF ≤3 pages |

---

## Phase 1 — Setup

```bash
cd Capstone_Project-CS03
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Get a HuggingFace token at https://huggingface.co/settings/tokens (free, read access). Set it:
```bash
export HUGGINGFACEHUB_API_TOKEN="hf_..."
```

Verify:
```bash
python -c "import PIL, requests, langchain_core; print('ok')"
```

No Ollama pull needed if using Groq/OpenAI for the text LLM. If using Ollama:
```bash
ollama pull gemma3:1b
```

---

## Phase 2 — Config and LLM provider

Copy `llm_provider.py` from CS01 (identical). Adapt `config.py`:

```python
# config.py
import os

DEFAULT_PROVIDER = "ollama"
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

# Text LLM models (for prompt enhancement only)
DEFAULT_MODELS = {
    "ollama":      {"prompt": "gemma3:1b"},
    "groq":        {"prompt": "openai/gpt-oss-20b"},
    "openai":      {"prompt": "gpt-4o-mini"},
    "huggingface": {"prompt": "google/gemma-3-1b-it"},
}

# Image generation model (always via HuggingFace Inference API)
DEFAULT_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"
# Alternative: "stabilityai/stable-diffusion-xl-base-1.0"

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN"}
IMAGE_KEY_ENV = "HUGGINGFACEHUB_API_TOKEN"

def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Resolve text LLM key."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key

def resolve_image_key() -> str:
    """Resolve HuggingFace key for image generation (always required)."""
    key = os.environ.get(IMAGE_KEY_ENV)
    if not key:
        raise SystemExit(f"Missing image key: export {IMAGE_KEY_ENV}\n"
                         f"Get a free token at https://huggingface.co/settings/tokens")
    return key
```

Note: CS03 has only ONE text LLM role (`prompt`), not two (`extract`/`score`). The second "LLM" is the
image model, which uses a separate API call (not LangChain).

Checkpoint: `resolve_image_key()` returns your token (or exits with a clear message).

---

## Phase 3 — Ad formats

### Concept: Ad size presets

Social platforms have specific image dimensions. Generating at the wrong size looks unprofessional.
Image models generate at fixed sizes (FLUX: 1024×1024 by default), so we generate at the model's
native resolution and **resize/crop with Pillow** to the target.

```python
# ad_formats.py
AD_FORMATS = {
    "instagram":       {"width": 1080, "height": 1080, "label": "Instagram Post (1:1)"},
    "facebook-banner": {"width": 1200, "height": 628,  "label": "Facebook Banner (1.91:1)"},
    "story":           {"width": 1080, "height": 1920, "label": "Story (9:16)"},
}

def get_size(format_name: str | None, width: int | None, height: int | None) -> tuple[int, int]:
    """Return (width, height) from a preset name or custom values. Default: instagram."""
    if width and height:
        return (width, height)
    fmt = AD_FORMATS.get(format_name or "instagram")
    if not fmt:
        raise SystemExit(f"Unknown format. Choices: {', '.join(AD_FORMATS)}")
    return (fmt["width"], fmt["height"])
```

Checkpoint: `get_size("facebook-banner", None, None)` → `(1200, 628)`

---

## Phase 4 — Image generation (HuggingFace Inference API)

### Concept: How the HuggingFace Inference API works for image generation

The HF Inference API is a free hosted endpoint. You send a text prompt via HTTP POST, and it returns
raw image bytes. No GPU, no model download, no `torch` or `diffusers` needed.

```
POST https://api-inference.huggingface.co/models/<model-id>
Headers: Authorization: Bearer <token>
Body: {"inputs": "a vibrant ad for summer sale..."}
Response: raw JPEG/PNG bytes (or JSON error)
```

### Concept: FLUX.1-schnell vs Stable Diffusion

| | FLUX.1-schnell | SD XL |
|---|---|---|
| Quality | High, photorealistic | Good, more artistic |
| Speed on HF API | ~5-15 seconds | ~10-20 seconds |
| Prompt adherence | Excellent | Good |
| Free on HF | yes | yes |
| Text in images | Moderate (diffusion models struggle with text) | Poor |

Both struggle with **text rendering inside images** (letters are garbled). That's why we overlay text
with Pillow in the compositor step, not in the prompt.

```python
# image_generator.py
import io
import logging
import requests
from PIL import Image

log = logging.getLogger(__name__)
API_URL = "https://api-inference.huggingface.co/models/{model}"

def generate_image(prompt: str, model: str, hf_token: str,
                   retries: int = 3, timeout: int = 120) -> Image.Image:
    """Call HuggingFace Inference API to generate an image from a text prompt.

    Returns a PIL Image. Retries on model-loading delays (503).
    """
    url = API_URL.format(model=model)
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {"inputs": prompt}
    for attempt in range(1, retries + 1):
        log.info("Generating image (attempt %d/%d, model=%s)...", attempt, retries, model)
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 200:
            return Image.open(io.BytesIO(resp.content))
        if resp.status_code == 503:
            # Model is loading; HF returns estimated_time
            import time
            wait = resp.json().get("estimated_time", 30)
            log.warning("Model loading, waiting %ds...", wait)
            time.sleep(min(wait, 60))
            continue
        resp.raise_for_status()  # 4xx/5xx → exception
    raise RuntimeError(f"Image generation failed after {retries} attempts")

def generate_variants(prompt: str, model: str, hf_token: str,
                      count: int = 1, retries: int = 3) -> list[Image.Image]:
    """Generate `count` candidate images (each call produces a different image)."""
    return [generate_image(prompt, model, hf_token, retries) for _ in range(count)]
```

### Why `requests` instead of `huggingface_hub`?

`huggingface_hub.InferenceClient` also works, but `requests` has zero extra dependencies and
makes the HTTP call transparent. Either is fine. If you prefer the client:

```python
from huggingface_hub import InferenceClient
client = InferenceClient(token=hf_token)
image = client.text_to_image(prompt, model=model)  # returns PIL.Image
```

Checkpoint: generate a test image and save it:
```python
img = generate_image("a bright advertisement for coffee", "black-forest-labs/FLUX.1-schnell", token)
img.save("test.png")
# Open test.png — you should see a coffee-themed image
```

---

## Phase 5 — Prompt enhancement (text LLM)

### Concept: Why enhance the prompt?

Users type short ad text: "50% Off Summer Sale". But image models produce better results with
detailed prompts: "A vibrant retail advertisement, 50% off summer sale, bright orange and yellow
gradient background, modern flat design, bold white typography, professional product photography style,
clean composition, commercial quality."

The text LLM bridges this gap. This is the first "LLM" for rule 5.

### Concept: Prompt engineering for image generation

A good image prompt has:
1. **Subject:** what the image shows
2. **Style:** flat design, photorealistic, minimalist, retro
3. **Composition:** centered, rule of thirds, close-up
4. **Mood/color:** bright, warm, cool tones, specific colors
5. **Quality boosters:** "professional", "commercial quality", "4K", "sharp focus"
6. **Negative concepts to avoid:** mention what NOT to include (blurry, text, watermark)

The LLM should add these automatically based on the ad text, brand and style.

```python
# prompt_enhancer.py
import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

log = logging.getLogger(__name__)

ENHANCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert advertising creative director. Convert the user's short ad description "
     "into a detailed image-generation prompt for a text-to-image AI model.\n"
     "RULES:\n"
     "1) Describe the VISUAL scene only. Do NOT include any text/words/letters in the prompt "
     "   (text will be overlaid separately).\n"
     "2) Include: subject, style, composition, lighting, color palette, mood.\n"
     "3) End with quality boosters: 'professional advertisement, commercial quality, sharp focus'\n"
     "4) Keep it under 200 words.\n"
     "5) If a brand name is given, incorporate its visual identity (do NOT write the brand name "
     "   as text in the image).\n"
     "6) If a style is given (modern/retro/minimal/luxury/playful), match it.\n"
     "Output ONLY the image prompt, nothing else."),
    ("human", "AD TEXT: {ad_text}\nBRAND: {brand}\nSTYLE: {style}"),
])

def enhance_prompt(llm, ad_text: str, brand: str = "", style: str = "modern") -> str:
    """Use the text LLM to convert short ad text into a detailed image-generation prompt."""
    chain = ENHANCE_PROMPT | llm | StrOutputParser()
    enhanced = chain.invoke({"ad_text": ad_text, "brand": brand or "generic",
                             "style": style or "modern"})
    log.info("Enhanced prompt: %s", enhanced[:100])
    return enhanced.strip()
```

Note: **no structured_call / JSON here**. The output is plain text (the image prompt), not JSON. We use
`StrOutputParser` directly. No retries needed because any text output is usable.

Important: the prompt says "do NOT include text/words/letters." This is because diffusion models
render text poorly (garbled letters). We overlay text with Pillow instead.

Checkpoint: `enhance_prompt(llm, "50% Off Summer Sale", "ShopMax", "modern")` returns a paragraph.

---

## Phase 6 — Compositor (Pillow)

### Concept: Why compositing instead of generating text in the image?

Diffusion models cannot reliably render text. The word "SALE" comes out as "SAEL" or blurry.
Professional ads need pixel-perfect typography. So:
1. Generate the **visual/background** with the image model (no text in the prompt)
2. **Overlay text** with Pillow using a real font (crisp, correct, any language)
3. Optionally overlay a **logo** image

This is how real ad tools work (Canva, Adobe Express).

### Concept: Pillow compositing operations

```python
# compositor.py
import logging
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

log = logging.getLogger(__name__)

# Try to use a system font; fall back to Pillow's default
def _get_font(size: int = 48) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bold sans-serif font at the given size."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",           # macOS
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
        "C:/Windows/Fonts/arialbd.ttf",                  # Windows
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()   # last resort (small bitmap font)


def resize_to_format(img: Image.Image, width: int, height: int) -> Image.Image:
    """Resize and center-crop the image to exactly (width, height).

    Uses cover-crop: scale so the image covers the target, then crop the center.
    This avoids stretching or black bars.
    """
    # Scale to cover
    scale = max(width / img.width, height / img.height)
    new_w, new_h = int(img.width * scale), int(img.height * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    # Center crop
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return img.crop((left, top, left + width, top + height))


def add_text_overlay(img: Image.Image, text: str,
                     position: str = "bottom",
                     font_size: int = 48,
                     text_color: str = "white",
                     bg_opacity: int = 160) -> Image.Image:
    """Draw ad text on the image with a semi-transparent background strip.

    `position`: "top", "center", or "bottom".
    """
    img = img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _get_font(font_size)
    # Measure text
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Position the strip
    padding = 20
    strip_h = th + 2 * padding
    if position == "top":
        y = 0
    elif position == "center":
        y = (img.height - strip_h) // 2
    else:  # bottom
        y = img.height - strip_h
    # Draw semi-transparent background strip
    draw.rectangle([(0, y), (img.width, y + strip_h)], fill=(0, 0, 0, bg_opacity))
    # Draw text centered in the strip
    tx = (img.width - tw) // 2
    ty = y + padding
    draw.text((tx, ty), text, font=font, fill=text_color)
    return Image.alpha_composite(img, overlay).convert("RGB")


def add_logo(img: Image.Image, logo_path: str,
             position: str = "top-right",
             max_size: int = 120) -> Image.Image:
    """Paste a logo image (with transparency) onto the ad."""
    logo = Image.open(logo_path).convert("RGBA")
    # Scale logo to max_size keeping aspect ratio
    logo.thumbnail((max_size, max_size), Image.LANCZOS)
    margin = 20
    if "right" in position:
        x = img.width - logo.width - margin
    else:
        x = margin
    if "bottom" in position:
        y = img.height - logo.height - margin
    else:
        y = margin
    img = img.convert("RGBA")
    img.paste(logo, (x, y), logo)   # logo's alpha channel used as mask
    return img.convert("RGB")


def apply_template(generated: Image.Image, template_path: str) -> Image.Image:
    """Composite the generated image onto a template/background image.

    The template is loaded and the generated image is resized to fit, then pasted
    at center. If the template has transparency, the generated image shows through.
    """
    template = Image.open(template_path).convert("RGBA")
    generated = resize_to_format(generated, template.width, template.height)
    generated = generated.convert("RGBA")
    # Put generated behind template (template's transparent areas show the generated image)
    result = Image.alpha_composite(generated, template)
    return result.convert("RGB")


def compose_ad(generated: Image.Image, width: int, height: int,
               ad_text: str, logo_path: str | None = None,
               template_path: str | None = None,
               text_position: str = "bottom",
               font_size: int = 48) -> Image.Image:
    """Full compositing pipeline: resize → template → text → logo → final PNG."""
    if template_path:
        img = apply_template(generated, template_path)
    else:
        img = resize_to_format(generated, width, height)
    img = add_text_overlay(img, ad_text, position=text_position, font_size=font_size)
    if logo_path:
        img = add_logo(img, logo_path)
    return img
```

### Concept: Cover-crop resizing

Image models output square images (1024×1024). Ads need different aspect ratios. Options:
- **Stretch:** distorts the image (bad)
- **Letterbox:** adds black bars (ugly)
- **Cover-crop:** scale to fill, crop the excess (best — same as CSS `object-fit: cover`)

```
 1024×1024 generated  →  scale to 1200×1200  →  crop to 1200×628 (facebook banner)
                            (covers width)        (cut top/bottom)
```

Checkpoint: load any image, `compose_ad(img, 1200, 628, "SALE 50% OFF", logo_path=None)` → open the result.

---

## Phase 7 — `main.py` (CLI)

```python
# main.py — pseudocode
import argparse, logging
from pathlib import Path
from config import (DEFAULT_IMAGE_MODEL, DEFAULT_MODELS, DEFAULT_PROVIDER, PROVIDERS,
                    resolve_api_key, resolve_image_key)
from llm_provider import get_llm, list_models
from ad_formats import get_size
from prompt_enhancer import enhance_prompt
from image_generator import generate_variants
from compositor import compose_ad

log = logging.getLogger("ad_creator")

def parse_args():
    ap = argparse.ArgumentParser(description="Advertisement Creator using Image Generation")
    ap.add_argument("--text", help="ad text / description (required unless --list-models)")
    ap.add_argument("--brand", default="", help="brand name (optional)")
    ap.add_argument("--style", default="modern",
                    help="visual style: modern, retro, minimal, luxury, playful (default: modern)")
    ap.add_argument("--format", dest="ad_format", help="preset: instagram, facebook-banner, story")
    ap.add_argument("--width", type=int); ap.add_argument("--height", type=int)
    ap.add_argument("--output", default="./output")
    ap.add_argument("--logo", help="path to logo image (PNG with transparency)")
    ap.add_argument("--template", help="path to template/background image")
    ap.add_argument("--variants", type=int, default=1, help="number of candidate images (default 1)")
    ap.add_argument("--image-model", default=DEFAULT_IMAGE_MODEL,
                    help="HuggingFace model for image generation")
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS,
                    help="text LLM provider for prompt enhancement")
    ap.add_argument("--api-key", help="text LLM API key")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--raw-prompt", action="store_true",
                    help="skip LLM prompt enhancement; use --text as the image prompt directly")
    ap.add_argument("--text-position", default="bottom", choices=["top", "center", "bottom"])
    ap.add_argument("--font-size", type=int, default=48)
    ap.add_argument("--retries", type=int, default=3)
    return ap.parse_args()

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()

    # --list-models
    if a.list_models:
        key = resolve_api_key(a.provider, a.api_key)
        print("\n".join(list_models(a.provider, key)))
        return

    if not a.text:
        raise SystemExit("--text is required")

    # Resolve keys
    hf_token = resolve_image_key()     # always needed for image gen
    width, height = get_size(a.ad_format, a.width, a.height)

    # Step 1: Enhance prompt (text LLM)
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
    images = generate_variants(image_prompt, a.image_model, hf_token, a.variants, a.retries)

    # Step 3: Composite and save
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, raw_img in enumerate(images):
        final = compose_ad(raw_img, width, height, a.text,
                           logo_path=a.logo, template_path=a.template,
                           text_position=a.text_position, font_size=a.font_size)
        name = f"ad_{i+1:03d}.png"
        final.save(out_dir / name)
        log.info("Saved %s (%dx%d)", out_dir / name, width, height)
    log.info("Done: %d ad(s) in %s", len(images), out_dir)

if __name__ == "__main__":
    main()
```

Important details:
- **`--raw-prompt`** skips the text LLM entirely (useful for testing image gen with an exact prompt).
  When skipped, only one model is used. The report should describe the full pipeline with both.
- **`--text` goes into the text overlay**, not the image prompt. The enhanced prompt describes
  visuals only (no text/letters). The original ad text is overlaid with Pillow.
- **`--logo`** must be a PNG with transparency to look good.

Checkpoint: every command in `execution.txt` runs and produces a PNG in `output/`.

---

## Phase 8 — Tests and Report

### Tests (project root `tests/`, not submitted)

```python
# tests/conftest.py
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "Codebase"))
```

Test ideas (all offline, no API calls):
1. **ad_formats:** `get_size("instagram", None, None)` → (1080, 1080); unknown format → SystemExit
2. **compositor resize:** 1024×1024 → 1200×628 (cover-crop); check output dimensions
3. **compositor text overlay:** add text to a blank image, verify it doesn't crash
4. **compositor logo:** paste a small logo, verify output has correct size
5. **prompt enhancer:** mock the LLM, verify output is a non-empty string
6. **image_generator:** mock `requests.post` to return fake image bytes, verify PIL.Image returned
7. **config:** `resolve_image_key()` without env var → SystemExit

### Report (≤3 pages, 12pt, PDF in `Report/`)
1. Objective and scope
2. Models and justification:
   - Text LLM (Gemma/GPT-oss): understands advertising concepts, generates detailed visual prompts
   - FLUX.1-schnell: leading open-source text-to-image model, high prompt adherence, free on HF API
   - SD XL: alternative image model (mention as `--image-model` option)
   - HiDream: considered but not available on the free HF Inference API tier (rule 8j)
   - Clipdrop/NightCafe: considered but require paid API keys and are not open-source (rule 8j)
3. Pipeline diagram
4. Prompt engineering: why separate visual prompt from text overlay; LLM prompt design
5. Compositing: cover-crop resizing, text overlay with semi-transparent background, logo handling
6. Results: sample ads (screenshots), different formats, with/without logo
7. Limitations: diffusion models can't render text in images; HF API rate limits; image quality depends on prompt quality

---

## Advanced concepts reference

### A. How diffusion models work (high level, for the report)

Diffusion models learn to remove noise from images. Training: take a real image, add noise step by step
until it's pure static, then train a neural network to reverse each step. Generation: start from random
noise, denoise step by step, guided by a text prompt (via CLIP/T5 text encoder).

```
random noise  →  denoise  →  denoise  →  ...  →  final image
                  ↑ prompt    ↑ prompt
                  guides      guides
                  each step   each step
```

FLUX.1 uses a "flow matching" variant (rectified flow) which is mathematically cleaner and converges
faster than the original DDPM/DDIM formulation used in SD 1.5.

### B. HuggingFace Inference API details

- Free tier: ~1000 requests/day, models load on demand (first call may take 30-60 seconds, then cached)
- 503 response = model loading; `estimated_time` field tells you how long to wait
- Payload options: `{"inputs": "prompt", "parameters": {"negative_prompt": "blurry, text, watermark"}}`
- Negative prompts help avoid common artifacts
- Not all models are served; check https://huggingface.co/models?inference=warm&pipeline_tag=text-to-image

### C. Text rendering in AI images

Diffusion models process images as pixel grids, not as text. They have no "font renderer." The text
encoder (CLIP/T5) maps the word "SALE" to a visual concept, but the denoiser must reconstruct each
letter pixel by pixel, which often fails. FLUX.1 is better than SD at this, but still unreliable.

**Solution:** generate the image without text, then overlay with Pillow using a real font. This is what
professional tools (Canva, Adobe Express) do.

### D. Negative prompts

Some models accept `negative_prompt` to suppress unwanted features:
```python
payload = {
    "inputs": enhanced_prompt,
    "parameters": {
        "negative_prompt": "blurry, low quality, text, watermark, logo, cropped, deformed"
    }
}
```
Not all HF API models support this parameter. FLUX.1-schnell does not use negative prompts
(it's a rectified-flow model). SD XL does.

---

## Final checklist before zipping
- [ ] `Codebase/` has only `.py` + `execution.txt`; no images, assets, output, `__pycache__/`, keys
- [ ] Docstring/comment on every function
- [ ] `python main.py ...` works from `Codebase/` in a clean venv
- [ ] Two distinct models in default run (text LLM + image model)
- [ ] `Report/` holds the PDF (≤3 pages, 12pt), matching the code
- [ ] Folder named `Capstone_Project-CS03`

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS03"
rsync -a --exclude assets --exclude output --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS03/Codebase Capstone_Project-CS03/Report "$STAGE/Capstone_Project-CS03/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS03.zip Capstone_Project-CS03)
unzip -l ~/Desktop/Capstone_Project-CS03.zip
```
