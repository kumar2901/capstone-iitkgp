# CS04 — Multimodal Medical Assistant

Terminal-based medical assistant that analyses medical images and patient text, then holds an interactive
conversation. Uses two models: a vision LLM (Ollama llava) for image analysis and a text LLM (Groq) for
medical reasoning and conversation. No GUI.

Pipeline: `image → llava (describe) + patient text → text LLM (extract) → conversation engine (text LLM + history) → terminal chat`

- **Model 1 (vision):** Ollama `llava` — analyses medical images (X-rays, MRIs, etc.)
- **Model 2 (text):** Groq `openai/gpt-oss-20b` — medical text QA, entity extraction, conversation
- **Output:** Interactive conversation with follow-up support; or single-answer mode

⚕️ **DISCLAIMER:** Educational project only. Does NOT provide medical diagnosis.

Build steps: see `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup
Requires Python 3.12+ and Ollama.
```bash
cd Capstone_Project-CS04
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Vision model (local, ~4.7GB download)
brew install ollama          # or https://ollama.com/download
ollama serve                 # keep running
ollama pull llava
```

## 2. API keys

| Key | For | Required |
|-----|-----|----------|
| `GROQ_API_KEY` | Text LLM (default) | yes (unless `--provider ollama`) |
| none | Vision model (Ollama llava, local) | Ollama must be running |

```bash
export GROQ_API_KEY='<your key>'
```

## 3. Prepare input (testing only, never submitted)

| Input | Required | Format | Purpose |
|-------|----------|--------|---------|
| `--image` | at least one of image or text | `.png`, `.jpg`, `.jpeg` | Medical image (X-ray, MRI, CT, pathology) |
| `--text` | at least one of image or text | `.txt` | Patient notes, prescriptions, discharge summaries |

```
Codebase/
  data/      xray.png, patient_notes.txt    <- test data, local only
  output/                                    <- saved conversations
```

### Where to get sample medical images
- **Chest X-rays:** Kaggle "NIH Chest X-rays" or "CheXpert" (PNG)
- **Skin lesions:** Kaggle "ISIC 2019" (dermoscopy images)
- **Brain MRI:** Kaggle "Brain MRI Segmentation"
- **Educational images:** search for "normal chest X-ray educational" (public domain only)
- Do NOT use real patient data. All test images should be from de-identified public datasets.
- Rule 6c: do not include any input/output data in the submission zip.

---

## 4. Run

### Interactive conversation with an image
```bash
python main.py --image ./data/xray.png
```
The assistant analyses the image, then you can ask questions:
```
📋 Image analysis:
  The image shows a posteroanterior chest X-ray...

Type your questions (type 'quit' to exit):

👤 You: What abnormalities do you see?
🤖 The image shows... Please consult a healthcare professional.

👤 You: Is this consistent with pneumonia?
🤖 Based on the image analysis... Please consult a healthcare professional.

👤 You: quit
```

### Image + patient notes
```bash
python main.py --image ./data/xray.png --text ./data/patient_notes.txt
```

### Text only (no image)
```bash
python main.py --text ./data/patient_notes.txt
```

### Single question (non-interactive)
```bash
python main.py --image ./data/xray.png --question 'What abnormalities do you see?'
```

### Fully local (Ollama for both text and vision)
```bash
ollama pull llama3.2:3b
python main.py --image ./data/xray.png --provider ollama
```

### Save conversation
```bash
python main.py --image ./data/xray.png --save-chat ./output/conversation.json
```

---

## 5. Command-line options

| Option | Meaning |
|--------|---------|
| `--image PATH` | Medical image file (`.png`/`.jpg`) |
| `--text PATH` | Patient notes/prescription file (`.txt`) |
| `--question TEXT` | Single question (non-interactive; prints answer and exits) |
| `--provider NAME` | Text LLM: `groq` (default), `ollama`, `openai`, `huggingface` |
| `--text-model ID` | Override text LLM model |
| `--vision-model ID` | Override Ollama vision model (default: `llava`) |
| `--api-key KEY` | Text LLM API key |
| `--list-models` | Print available text LLM models and exit |
| `--save-chat PATH` | Save conversation to JSON file |

---

## 6. How it works

### Step 1: Image analysis (Ollama llava)
The image is sent to `llava` with a medical-focused prompt. llava generates a natural language
description: structures, potential abnormalities, imaging modality, quality notes.

### Step 2: Patient text processing (Groq text LLM)
Patient notes are parsed to extract: demographics, symptoms, vitals, medications, history, diagnosis.
The text LLM produces a structured summary.

### Step 3: Conversation (Groq text LLM + history)
The image description + patient summary + user question are combined. The text LLM generates a
response. Full conversation history is maintained for follow-up questions.

**Why two models?** llava is good at seeing (describing images) but weak at reasoning.
The text LLM is strong at reasoning but can't see images. Chaining them gives both capabilities.

---

## 7. Conversation commands

| Command | What it does |
|---------|--------------|
| type a question | The assistant answers using image + text context |
| `history` | Print the full conversation so far |
| `quit` / `exit` / `done` | End the conversation |
| Ctrl-D | End the conversation |

---

## 8. Tests (optional, not submitted)
```bash
cd Capstone_Project-CS04 && pytest -q
```

---

## 9. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing key: export GROQ_API_KEY` | set the key in your terminal |
| `Connection refused` (Ollama) | start `ollama serve` |
| `model not found` (llava) | `ollama pull llava` |
| Image not found | check the `--image` path; run from `Codebase/` |
| `No image or text provided` | pass at least one of `--image` or `--text` |
| Slow vision analysis | llava 7B is ~10-30s on Apple Silicon; use `llava:7b` not `llava:13b` |
| Poor image analysis | llava is a general model, not medically trained; known limitation |

---

## 10. Security and ethics
- API keys from environment variables or `--api-key` only; never in code.
- Medical disclaimer on every conversation start and in every response.
- Do NOT use real patient data for testing. Use de-identified public datasets only.
- This tool is for educational purposes; it does not provide medical diagnosis.

---

## 11. Submission (instructions 6–8)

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
- Two distinct LLMs: Ollama llava (vision) + Groq text LLM (reasoning/conversation)
