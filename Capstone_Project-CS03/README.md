# CS03 — Advertisement Creator Using Image Generation

Terminal tool that generates advertisement images from a short text description. Uses two models:
a text LLM to craft a detailed image prompt, and a diffusion model (FLUX/SD) to generate the visual.
Text, logo and template are composited with Pillow. No GUI.

Pipeline: `ad text → prompt enhancer (text LLM) → image generator (FLUX via HF API) → compositor (Pillow) → final ad PNG`

- **Model 1 (text LLM):** enhances short ad text into a detailed image prompt (Ollama/Groq/OpenAI/HF)
- **Model 2 (image):** generates the visual (HuggingFace Inference API — FLUX.1-schnell default)
- Text is overlaid with Pillow (diffusion models can't render letters reliably)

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
| `HUGGINGFACEHUB_API_TOKEN` | Image generation (always) | **yes** | https://huggingface.co/settings/tokens (free, read access) |
| `GROQ_API_KEY` | Text LLM (if `--provider groq`) | only with Groq | https://console.groq.com/keys |
| `OPENAI_API_KEY` | Text LLM (if `--provider openai`) | only with OpenAI | OpenAI dashboard |
| none | Text LLM (if `--provider ollama`) | Ollama must be running | `brew install ollama && ollama pull gemma3:1b` |

```bash
export HUGGINGFACEHUB_API_TOKEN="hf_..."    # always needed
export GROQ_API_KEY="..."                    # only if using --provider groq
```

## 3. Prepare input (optional)
All commands run from `Codebase/`. No input files are required for a basic run.

| Input | Required | Format | Purpose |
|-------|----------|--------|---------|
| `--text` | yes | quoted string | The ad headline or description |
| `--logo` | no | PNG (with transparency) | Overlaid on the final ad (top-right by default) |
| `--template` | no | PNG/JPEG | Background/frame; generated image is composited behind it |

```
Codebase/
  assets/     logo.png, template.png   <- optional, local only
  output/                              <- generated ads appear here
```

---

## 4. Run — examples

### Basic (Ollama for text LLM + HuggingFace for image)
```bash
ollama serve                # keep running
ollama pull gemma3:1b
python main.py --text "50% Off Summer Sale - Shop Now!" --output ./output
```

### With Groq for prompt enhancement (faster, no local model)
```bash
export GROQ_API_KEY="..."
python main.py --text "New wireless earbuds launch" --brand "TechPulse" --style modern --provider groq
```

### Different ad formats
```bash
python main.py --text "Holiday Special" --format instagram        # 1080×1080
python main.py --text "Holiday Special" --format facebook-banner  # 1200×628
python main.py --text "Holiday Special" --format story            # 1080×1920
python main.py --text "Holiday Special" --width 1200 --height 628 # custom
```

### With logo and template
```bash
python main.py --text "Grand Opening" --logo ./assets/logo.png
python main.py --text "Fresh Coffee" --template ./assets/template.png
```

### Multiple candidate images
```bash
python main.py --text "Summer Vibes Collection" --variants 3
# → output/ad_001.png, ad_002.png, ad_003.png
```

### Skip LLM, use raw prompt for image gen
```bash
python main.py --text "A vibrant red sports car in a desert landscape" --raw-prompt
```

### Switch image model
```bash
python main.py --text "Luxury Watch" --image-model stabilityai/stable-diffusion-xl-base-1.0
```

---

## 5. Command-line options

| Option | Meaning |
|--------|---------|
| `--text TEXT` | Ad text / description (required) |
| `--brand NAME` | Brand name (guides the visual style) |
| `--style STYLE` | `modern`, `retro`, `minimal`, `luxury`, `playful` (default: modern) |
| `--format NAME` | Preset: `instagram` (1080×1080), `facebook-banner` (1200×628), `story` (1080×1920) |
| `--width N` / `--height N` | Custom size (overrides `--format`) |
| `--output DIR` | Output folder (default `./output`) |
| `--logo PATH` | Logo PNG (overlaid top-right) |
| `--template PATH` | Template/background image |
| `--variants N` | Generate N candidate images (default 1) |
| `--image-model ID` | HuggingFace model for image gen (default `black-forest-labs/FLUX.1-schnell`) |
| `--provider NAME` | Text LLM provider: `ollama` (default), `groq`, `openai`, `huggingface` |
| `--api-key KEY` | Text LLM API key |
| `--list-models` | Print available models for the text LLM provider |
| `--raw-prompt` | Skip LLM enhancement; use `--text` as the image prompt directly |
| `--text-position POS` | `top`, `center`, `bottom` (default: bottom) |
| `--font-size N` | Font size for text overlay (default 48) |
| `--retries N` | Retries for image gen API (default 3) |

---

## 6. How it works

### Step 1: Prompt enhancement (text LLM)
Your short ad text ("50% Off Summer Sale") is expanded into a detailed image prompt by the text LLM:
> "A vibrant retail advertisement scene, summer theme with orange and yellow gradient, tropical leaves,
> bright sunlight, modern flat design, clean composition, professional product photography style,
> commercial quality, sharp focus"

The LLM is told NOT to include text/letters in the prompt (see step 3 for why).

### Step 2: Image generation (FLUX.1-schnell via HuggingFace API)
The enhanced prompt is sent to the HuggingFace Inference API. FLUX.1-schnell generates a 1024×1024 image.
First call may take 30-60 seconds (model loading); subsequent calls are faster (~5-15 seconds).

### Step 3: Compositing (Pillow)
The generated image is processed:
1. **Resize** to target format (cover-crop: scale to fill, crop center — no stretching or black bars)
2. **Template merge** (if `--template`): generated image goes behind the template
3. **Text overlay**: your ad text is drawn on a semi-transparent strip using a real system font
4. **Logo overlay** (if `--logo`): pasted with transparency support

Why text is overlaid, not generated: diffusion models render letters poorly ("SALE" → "SAEL").
Pillow uses a real font renderer for pixel-perfect text.

---

## 7. Tests (optional, not submitted)
```bash
cd Capstone_Project-CS03 && pytest -q
```

---

## 8. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing image key: export HUGGINGFACEHUB_API_TOKEN` | Get a free token at https://huggingface.co/settings/tokens |
| `503` / model loading | First call loads the model; wait and retry (automatic with `--retries`) |
| `429` / rate limit | HF free tier: ~1000 req/day. Wait or use a different model |
| `404` / model not found | Check the model ID at https://huggingface.co/models?pipeline_tag=text-to-image&inference=warm |
| Generated image has garbled text | Expected; don't put text in the image prompt. Use `--text` for overlay |
| Text overlay is tiny/unreadable | Increase `--font-size 72` |
| Logo looks wrong | Use a PNG with transparency; opaque backgrounds block the ad image |
| Black bars on the image | Shouldn't happen with cover-crop; file a bug if it does |
| `Connection refused` (Ollama) | Start `ollama serve` |

---

## 9. Security
- API keys come only from environment variables or `--api-key`; never in code.
- If a key is exposed, revoke it in the provider console and create a new one.

---

## 10. Submission (instructions 6–8)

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
