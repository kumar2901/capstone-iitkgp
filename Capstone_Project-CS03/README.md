# CS03 — Advertisement Creator Using Image Generation

Terminal tool that generates advertisement images. **Input:** ad text (`--text`) + an image advertisement template
(`--template`) + an optional logo (`--logo`). Uses two models: a text LLM to craft a detailed image prompt, and an
image-generation model to create the visual. Text, logo and template are composited with Pillow. No GUI.

Pipeline: `ad text → prompt enhancer (text LLM) → image generator (OpenAI gpt-image-1) → compositor (Pillow: template + text + logo) → final ad PNG`

- **Model 1 (text LLM, prompt enhancement):** **Ollama is the default** (local, no API key). `--provider groq`,
  `--provider openai` or `--provider huggingface` switch to a hosted API; key from the environment variable or `--api-key`.
- **Model 2 (image):** **OpenAI is the default** (`gpt-image-1`, automatic fallback to `dall-e-3`; `OPENAI_API_KEY`);
  `--image-provider huggingface` (FLUX) is an alternative; `--image-provider stability` is kept only for reference
  (Stability retired its image API).
- Text is overlaid with Pillow (image models render letters unreliably)

| Text LLM `--provider` | Prompt model | Key |
|-----------------------|--------------|-----|
| `ollama` (default) | `gemma3:1b` | none |
| `groq` | `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `huggingface` | `google/gemma-3-1b-it` | `HUGGINGFACEHUB_API_TOKEN` |

| `--image-provider` | Image model | Key |
|--------------------|-------------|-----|
| `openai` (default) | `gpt-image-1` (default; falls back to `dall-e-3` automatically if the key's organisation can't use it) or `dall-e-3` | `OPENAI_API_KEY` |
| `huggingface` | `black-forest-labs/FLUX.1-schnell` (may be blocked on corporate networks) | `HUGGINGFACEHUB_API_TOKEN` |
| `stability` (retired) | `sdxl` or `sd1.6`; Stability retired its image API (v2beta core/ultra/sd3 return 410 `endpoint_sunset`, v1 returns 503), kept only for reference / if Stability restores service | `STABILITY_API_KEY` |

Build steps: see `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup
Requires Python 3.12+.
```bash
cd Capstone_Project-CS03
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. API keys

| Key | For | Required | Get it |
|-----|-----|----------|--------|
| none | Text LLM (default `--provider ollama`) | Ollama must be running | `brew install ollama && ollama pull gemma3:1b` |
| `OPENAI_API_KEY` | Image generation (default `--image-provider openai`, gpt-image-1 / dall-e-3) and/or text LLM (`--provider openai`) | **yes** (unless another image provider) | OpenAI dashboard |
| `GROQ_API_KEY` | Text LLM (if `--provider groq`) | only with Groq | https://console.groq.com/keys |
| `HUGGINGFACEHUB_API_TOKEN` | Text LLM / FLUX image (`huggingface`) | only with HuggingFace | https://huggingface.co/settings/tokens |
| `STABILITY_API_KEY` | Image generation (`--image-provider stability`; API currently retired) | optional | https://platform.stability.ai/ |

```bash
ollama serve                                   # keep running (default text LLM, local)
ollama pull gemma3:1b
export OPENAI_API_KEY="<your-key>"             # default image provider (gpt-image-1)
export GROQ_API_KEY="<your-key>"               # only if using --provider groq
```
Instead of `export`, pass `--api-key <your-key>` (text LLM) or `--image-key <your-key>` (image provider).

## 3. Prepare input
All commands run from `Codebase/`.

| Input | Required | Format | Purpose |
|-------|----------|--------|---------|
| `--text` | yes | quoted string | The ad headline or description |
| `--template` | recommended | PNG/JPEG | Image advertisement template; it is scaled to the requested format size and the generated image is placed behind it (its transparent areas show the image); the output is always exactly the requested width×height |
| `--logo` | no | PNG (with transparency) | Overlaid on the final ad (top-right); its size scales with the format |

```
Codebase/
  assets/     template.png, logo.png   <- local only
  output/                              <- generated ads appear here (ad_<format>_<YYYYmmdd_HHMMSS>_<n>.png)
```
Output files are named `ad_<format>_<YYYYmmdd_HHMMSS>_<n>.png` (e.g. `ad_instagram_20261211_101500_01.png`); the format
tag is the `--format` preset or `WIDTHxHEIGHT`, so earlier ads are never overwritten.

---

## 4. Run — examples (same as `Codebase/execution.txt`)

### 1) Ad text + image advertisement template + logo (default Ollama text LLM, OpenAI gpt-image-1 image)
```bash
python main.py --text 'Grand Opening' --template ./assets/template.png --logo ./assets/logo.png --output ./output
```

### 2) Same with Groq for prompt enhancement, Facebook banner size (template is scaled to 1200x628)
```bash
export GROQ_API_KEY="<your-key>"
python main.py --text 'Grand Opening' --template ./assets/template.png --logo ./assets/logo.png --format facebook-banner --provider groq --output ./output
```

### 3)–5) Ad formats
```bash
# 3) Product/brand ad, Instagram preset (1080x1080, the default size)
python main.py --text 'New wireless earbuds launch' --brand 'TechPulse' --style modern --provider groq --output ./output
# 4) Facebook banner preset (1200x628)
python main.py --text '50 percent Off Summer Sale laptop' --brand 'MegaDeals' --style vibrant --format facebook-banner --provider groq --output ./output
# 5) Story preset (1080x1920) or custom size
python main.py --text 'Holiday Special' --format story --output ./output
python main.py --text 'Holiday Special' --width 1200 --height 628 --output ./output
```

### 6) Multiple candidate images
```bash
python main.py --text 'Summer Vibes Collection' --variants 3 --output ./output
# → output/ad_1080x1080_<YYYYmmdd_HHMMSS>_01.png, ..._02.png, ..._03.png
```

### 7) OpenAI for both text LLM and image (gpt-image-1)
```bash
python main.py --text 'Luxury Watch' --provider openai --image-provider openai --output ./output
```

### 8) Skip LLM prompt enhancement (use raw text as image prompt)
```bash
python main.py --text 'A vibrant red sports car in a desert landscape' --raw-prompt --output ./output
```

### 9) Long ad text (wrapped and auto-shrunk to fit) with a different OpenAI image model (dall-e-3)
```bash
python main.py --text 'Grand Opening Sale this weekend only: 50 percent off all running shoes and free shipping on every order' --image-model dall-e-3 --provider groq --output ./output
```

### 10) List available text LLM models (groq/openai)
```bash
python main.py --provider groq --list-models
```

### 11) Stability AI image provider (only if Stability restores its image API)
```bash
export STABILITY_API_KEY="<your-key>"
python main.py --text 'Grand Opening' --image-provider stability --image-model sdxl --output ./output
```

---

## 5. Command-line options

| Option | Meaning |
|--------|---------|
| `--text TEXT` | Ad text / description (required) |
| `--brand NAME` | Brand name (guides the visual style) |
| `--style STYLE` | free text, e.g. `modern`, `retro`, `minimal`, `luxury`, `playful`, `vibrant` (default: modern) |
| `--format NAME` | Preset: `instagram` (1080×1080, default), `facebook-banner` (1200×628), `story` (1080×1920) |
| `--width N` / `--height N` | Custom size (overrides `--format`) |
| `--output DIR` | Output folder (default `./output`) |
| `--template PATH` | Image advertisement template (scaled to the requested format size) |
| `--logo PATH` | Logo PNG (overlaid top-right, size scales with the format) |
| `--variants N` | Generate N candidate images (default 1) |
| `--image-provider NAME` | `openai` (default, gpt-image-1 / dall-e-3), `huggingface` (FLUX), `stability` (retired API, reference only) |
| `--image-model ID` | Override the image model (default depends on `--image-provider`; OpenAI: `gpt-image-1` (default) or `dall-e-3`; Stability: `sdxl`, `sd1.6` or a Stability engine id) |
| `--image-key KEY` | Image provider API key (or set its environment variable) |
| `--provider NAME` | Text LLM provider: `ollama` (default), `groq`, `openai`, `huggingface` |
| `--api-key KEY` | Text LLM API key |
| `--list-models` | Print available models for the text LLM provider (groq/openai) |
| `--raw-prompt` | Skip LLM enhancement; use `--text` as the image prompt directly |
| `--text-position POS` | `top`, `center`, `bottom` (default: bottom) |
| `--font-size N` | Maximum font size for text overlay (default 48; shrinks automatically so the text fits) |
| `--retries N` | Retries for the HuggingFace image API (default 3) |

---

## 6. How it works

### Step 1: Prompt enhancement (text LLM)
Your short ad text ("50% Off Summer Sale") is expanded into a detailed image prompt by the text LLM:
> "A vibrant retail advertisement scene, summer theme with orange and yellow gradient, tropical leaves,
> bright sunlight, modern flat design, clean composition, professional product photography style,
> commercial quality, sharp focus"

The LLM is told NOT to include text/letters in the prompt (see step 3 for why).

### Step 2: Image generation (OpenAI by default)
The enhanced prompt is sent to the OpenAI Images API (`OPENAI_API_KEY` or `--image-key`; model `gpt-image-1` by default,
or `dall-e-3` with `--image-model`), which returns the image. If the key's organisation can't use `gpt-image-1`
(permission / not-found error), the code falls back to `dall-e-3` automatically. The requested size matches the ad
orientation (gpt-image-1: 1024×1024 / 1536×1024 / 1024×1536; dall-e-3: 1024×1024 / 1792×1024 / 1024×1792), and Pillow
then crops to the exact ad size.
Alternatives: `--image-provider huggingface` (FLUX.1-schnell; the first call may take 30-60 seconds while the model
loads, retried automatically; may be blocked on corporate networks) or `--image-provider stability` (`sdxl` / `sd1.6`;
Stability retired its image API, so this is kept only for reference / if Stability restores service).

### Step 3: Compositing (Pillow)
The generated image is processed:
1. **Resize** to target format (cover-crop: scale to fill, crop center — no stretching or black bars)
2. **Template merge** (if `--template`): the template is scaled to the requested format size and the generated image
   is placed behind it (output is always exactly the requested width×height)
3. **Text overlay**: your ad text is drawn on a semi-transparent strip using a real system font; it is word-wrapped by
   pixel width and the font auto-shrinks until the text fits (at most 40% of the image height)
4. **Logo overlay** (if `--logo`): pasted with transparency support; its size scales with the format

Why text is overlaid, not generated: image models render letters unreliably ("SALE" → "SAEL").
Pillow uses a real font renderer for pixel-perfect text.

---

## 7. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing image key: export OPENAI_API_KEY` | Export your OpenAI key (or pass `--image-key`), or use `--image-provider huggingface` |
| `403` / organisation must be verified (gpt-image-1) | Handled: the code falls back to `dall-e-3` automatically (or pass `--image-model dall-e-3`) |
| `400 Unknown parameter: 'response_format'` (OpenAI) | Fixed in the current code (it no longer sends `response_format`); update your code |
| `Stability AI error (410)` `endpoint_sunset` / `(503)` | Stability retired its image API; use the default `--image-provider openai` |
| `Stability AI error (402)` | Out of credits; top up or switch `--image-provider` |
| `Missing key: pass --api-key or export GROQ_API_KEY` | Only for `--provider groq`; the default Ollama needs no key |
| `503` / model loading (HuggingFace) | First call loads the model; retried automatically (`--retries`) |
| `404` / model not found (HuggingFace) | Check the model ID at https://huggingface.co/models?pipeline_tag=text-to-image&inference=warm |
| Generated image has garbled text | Expected; don't put text in the image prompt. Use `--text` for overlay |
| Text overlay is tiny/unreadable | Increase `--font-size 72` |
| Logo looks wrong | Use a PNG with transparency; opaque backgrounds block the ad image |
| Black bars on the image | Shouldn't happen with cover-crop; file a bug if it does |
| `Connection refused` / `model not found` (Ollama) | Start `ollama serve`; `ollama pull gemma3:1b` |

---

## 8. Security
- API keys come only from environment variables or `--api-key`; never in code.
- If a key is exposed, revoke it in the provider console and create a new one.

---

## 9. Submission (instructions 6–8)

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS03"
rsync -a --exclude assets --exclude output --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS03/Codebase Capstone_Project-CS03/Report "$STAGE/Capstone_Project-CS03/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS03.zip Capstone_Project-CS03)
unzip -l ~/Desktop/Capstone_Project-CS03.zip
```

Checklist:
- Folder name `Capstone_Project-CS03`
- `Codebase/`: `main.py`, other `.py` files and `execution.txt` only; no images, assets, output, keys
- `Report/`: final PDF (≤3 pages, font ≥12)
- Every function commented; runs from a terminal with no GUI
- Two distinct models: text LLM (prompt enhancement) + image model (generation)
