# CS04 — Multimodal Medical Assistant

Terminal-based medical assistant that analyses medical images and patient text, then holds an interactive
conversation. Uses two models: a vision LLM for image analysis and a text LLM for medical reasoning and
conversation. No GUI.

Pipeline: `image → vision LLM (describe) + patient text → text LLM (extract) → conversation engine (text LLM + history) → terminal chat`

- **Providers:** **Ollama is the default** (local, no API key). `--provider groq` / `--provider openai` switch BOTH the
  text and the vision LLM to that API (key from the environment variable or `--api-key`); `--provider huggingface`
  switches the text LLM only (vision falls back to local Ollama). `--vision-provider` overrides the vision provider.
- **Output:** Interactive conversation with follow-up support; or single-answer mode
- **Robustness:** every API call is retried with back-off (2 s, 4 s; 3 attempts); a failed turn is reported and rolled
  back instead of crashing; with `--save-chat` the chat is always saved (even after an error or Ctrl+C). Questions about
  the image are automatically re-sent to the vision model (`image <question>` forces it).

| `--provider` | Text LLM (extraction + conversation) | Vision LLM (image analysis) | Key |
|--------------|--------------------------------------|-----------------------------|-----|
| `ollama` (default) | `llama3.2:3b` | `llava` | none |
| `groq` | `openai/gpt-oss-20b` | `qwen/qwen3.8-27b` | `GROQ_API_KEY` |
| `openai` | `gpt-4o-mini` | `gpt-4o` | `OPENAI_API_KEY` |
| `huggingface` | `google/gemma-3-1b-it` | `llava` (falls back to Ollama) | `HUGGINGFACEHUB_API_TOKEN` |

⚕️ **DISCLAIMER:** Educational project only. Does NOT provide medical diagnosis. The disclaimer is printed at the
start of every session and every response ends with a "consult a healthcare professional" disclaimer (appended in code
to any answer that lacks one).

Build steps: see `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup
Requires Python 3.12+ (and Ollama for the default local provider).
```bash
cd Capstone_Project-CS04
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Default provider: Ollama (local, no key)
brew install ollama          # or https://ollama.com/download
ollama serve                 # keep running
ollama pull llama3.2:3b      # text LLM
ollama pull llava            # vision LLM (~4.7GB download)
```

## 2. API keys (only for hosted providers)

| Key | For | Required |
|-----|-----|----------|
| none | `--provider ollama` (default): text + vision | Ollama must be running |
| `GROQ_API_KEY` | `--provider groq` (text + vision) | only with Groq |
| `OPENAI_API_KEY` | `--provider openai` (text + vision) | only with OpenAI |
| `HUGGINGFACEHUB_API_TOKEN` | `--provider huggingface` (text only) | only with HuggingFace |

```bash
export GROQ_API_KEY="<your-key>"     # or pass --api-key <your-key>
```
If `--vision-provider` differs from `--provider`, its key is read from that provider's environment variable or
`--vision-key <your-key>`.

## 3. Prepare input (testing only, never submitted)

| Input | Required | Format | Purpose |
|-------|----------|--------|---------|
| `--image` | at least one of image or text | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` | Medical image (X-ray, MRI, CT, pathology) |
| `--text` | at least one of image or text | `.txt` | Patient notes, prescriptions, discharge summaries |

```
Codebase/
  data/      pneumonia_s1.jpeg, pneumonia_s2.jpeg, mri_s1.jpg, mri_ns1.jpeg,
             patient_pneumonia.txt, patient_adult_mismatch.txt,
             patient_mri.txt, patient_notes.txt                          <- test data, local only
  output/                                                                <- saved conversations
```
`patient_pneumonia.txt` is a fictional 4-year-old pediatric pneumonia case matching the pediatric X-ray;
`patient_adult_mismatch.txt` holds 62-year-old adult notes used for the cross-modal mismatch test (example 9).

### Where to get sample medical images
- **Chest X-rays:** Kaggle "NIH Chest X-rays" or "CheXpert" (PNG)
- **Skin lesions:** Kaggle "ISIC 2019" (dermoscopy images)
- **Brain MRI:** Kaggle "Brain MRI Segmentation"
- **Educational images:** search for "normal chest X-ray educational" (public domain only)
- Do NOT use real patient data. All test images should be from de-identified public datasets.
- Rule 6c: do not include any input/output data in the submission zip.

---

## 4. Run (same as `Codebase/execution.txt`, from `Codebase/`)

### 1) Pediatric pneumonia X-ray + matching patient notes (default: Ollama llama3.2:3b + llava)
```bash
python main.py --image ./data/pneumonia_s1.jpeg --text ./data/patient_pneumonia.txt
```
The assistant analyses the image and notes, then you can ask questions:
```
📋 Image analysis:
  The image shows a posteroanterior chest X-ray...

Type your questions ('image <question>' to re-check the image, 'history' to see the conversation, 'quit' to exit):

👤 You: What abnormalities do you see?
🔍 Re-examining the image for this question...
🤖 The image shows... Please consult a healthcare professional for proper diagnosis.

👤 You: quit
```

### 2)–4) Hosted providers (text + vision follow `--provider`)
```bash
# 2) Groq (text: openai/gpt-oss-20b, vision: qwen/qwen3.8-27b)
export GROQ_API_KEY="<your-key>"
python main.py --image ./data/pneumonia_s1.jpeg --text ./data/patient_pneumonia.txt --provider groq

# 3) Brain MRI + patient notes with Groq
python main.py --image ./data/mri_s1.jpg --text ./data/patient_mri.txt --provider groq

# 4) OpenAI (text: gpt-4o-mini, vision: gpt-4o)
export OPENAI_API_KEY="<your-key>"
python main.py --image ./data/mri_s1.jpg --text ./data/patient_mri.txt --provider openai
```

### 5) Text-only medical conversation (no image)
```bash
python main.py --text ./data/patient_notes.txt --provider groq
```

### 6) Single question (non-interactive), prints answer and exits
```bash
python main.py --image ./data/pneumonia_s1.jpeg --question 'What abnormalities do you see in this X-ray?' --provider groq
```

### 7) Mix providers: Groq text LLM with local Ollama vision
```bash
python main.py --image ./data/pneumonia_s1.jpeg --text ./data/patient_pneumonia.txt --provider groq --vision-provider ollama
```

### 8) Override models
```bash
python main.py --image ./data/mri_s1.jpg --provider groq --text-model openai/gpt-oss-120b --vision-model qwen/qwen3.8-27b
```

### 9) Cross-modal consistency test: adult (62F) notes with a pediatric X-ray (assistant should flag the mismatch)
```bash
python main.py --image ./data/pneumonia_s1.jpeg --text ./data/patient_adult_mismatch.txt --provider groq
```

### 10) Image follow-ups in the chat
Questions about the image (e.g. `is there opacity in the right lung?`) are re-checked by the vision model
automatically; force it with `image <question>`.

### 11) Save conversation to file (saved even if an API error or Ctrl+C ends the session)
```bash
python main.py --image ./data/pneumonia_s1.jpeg --text ./data/patient_pneumonia.txt --provider groq --save-chat ./output/conversation.json
```

---

## 5. Command-line options

| Option | Meaning |
|--------|---------|
| `--image PATH` | Medical image file (`.png`/`.jpg`/`.jpeg`/`.webp`/`.bmp`) |
| `--text PATH` | Patient notes/prescription file (`.txt`) |
| `--question TEXT` | Single question (non-interactive; prints answer and exits) |
| `--provider NAME` | `ollama` (default), `groq`, `openai`, `huggingface`; sets the text LLM and (except huggingface) the vision LLM |
| `--text-model ID` | Override text LLM model |
| `--vision-provider NAME` | Override vision provider: `ollama`, `groq`, `openai` (default: same as `--provider`; huggingface → ollama) |
| `--vision-model ID` | Override vision model (default per vision provider, see table above) |
| `--api-key KEY` | API key for `--provider` (or set its environment variable) |
| `--vision-key KEY` | API key for the vision provider if it differs from `--provider` |
| `--list-models` | Print available models (groq/openai) and exit |
| `--save-chat PATH` | Save conversation to JSON file (always saved, even after an error or Ctrl+C) |

---

## 6. How it works

### Step 1: Image analysis (vision LLM: llava / qwen/qwen3.8-27b / gpt-4o)
The image is sent to the vision model with a medical-focused prompt. It generates a natural language
description: structures, potential abnormalities, imaging modality, quality notes.

### Step 2: Patient text processing (text LLM)
Patient notes are parsed to extract: demographics, symptoms, vitals, medications, history, diagnosis.
The text LLM produces a structured summary.

### Step 3: Conversation (text LLM + history)
The image description + patient summary + user question are combined. The text LLM generates a
response. Full conversation history is maintained for follow-up questions. Questions about the image are first sent
back to the vision model and its focused findings are added to the context. Every API call is retried with back-off
(2 s, 4 s; 3 attempts); if a turn still fails it is reported and removed from the history, and the chat continues.

**Why two models?** The vision model is good at seeing (describing images); the text LLM is strong at reasoning and
conversation. Chaining them gives both capabilities.

---

## 7. Conversation commands

| Command | What it does |
|---------|--------------|
| type a question | The assistant answers using image + text context (image questions are re-checked by the vision model) |
| `image <question>` | Force the vision model to look at the image again for this question |
| `history` | Print the full conversation so far |
| `quit` / `exit` / `done` | End the conversation |
| Ctrl-D / Ctrl-C | End the conversation (chat is still saved with `--save-chat`) |

---

## 8. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing key: pass --api-key or export GROQ_API_KEY` | only for `--provider groq`; set the key in your terminal |
| `Connection refused` (Ollama) | start `ollama serve` |
| `model not found` (Ollama) | `ollama pull llama3.2:3b` and `ollama pull llava` |
| `404 model_not_found` (Groq/OpenAI) | run `--list-models` and pass `--text-model` / `--vision-model` |
| Image not found | check the `--image` path; run from `Codebase/` |
| `Provide --image and/or --text (at least one)` | pass at least one of `--image` or `--text` |
| Slow vision analysis | llava 7B is ~10-30s on Apple Silicon; use `llava:7b` not `llava:13b` |
| Poor image analysis | llava is a general model, not medically trained; known limitation |

---

## 9. Security and ethics
- API keys from environment variables or `--api-key` only; never in code.
- Medical disclaimer on every conversation start and in every response.
- Do NOT use real patient data for testing. Use de-identified public datasets only.
- This tool is for educational purposes; it does not provide medical diagnosis.

---

## 10. Submission (instructions 6–8)

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS04"
rsync -a --exclude data --exclude output --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS04/Codebase Capstone_Project-CS04/Report "$STAGE/Capstone_Project-CS04/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS04.zip Capstone_Project-CS04)
unzip -l ~/Desktop/Capstone_Project-CS04.zip
```

Checklist:
- Folder name `Capstone_Project-CS04`
- `Codebase/`: `main.py`, other `.py` files and `execution.txt` only; no images, patient data, output, keys
- `Report/`: final PDF (≤3 pages, font ≥12); includes medical disclaimer and ethics section
- Every function commented; runs from a terminal with no GUI
- Two distinct LLMs: vision LLM (e.g. llava) + text LLM (e.g. llama3.2:3b) for reasoning/conversation
