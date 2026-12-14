# CS04 — Multimodal Medical Assistant: Implementation Guide

You write the code; this guide gives concepts, file layout, key snippets, and checkpoints.
Add docstrings/comments to every function (rule 8c).

---

## 0. Scope (confirmed decisions)

| Topic | Decision |
|-------|----------|
| Structure | Flat `Codebase/`, only `.py` + `execution.txt`, CLI only, no GUI |
| LLM 1 (text) | Groq `openai/gpt-oss-20b` — medical text QA, conversation, entity extraction |
| LLM 2 (vision) | Ollama `llava` — analyse medical images (X-rays, MRIs, pathology) |
| Frameworks | LangChain (text LLM), Ollama Python client (vision), Pillow (image loading) |
| Image input | PNG/JPEG only; no DICOM (mention pydicom in report as future work, rule 8j) |
| Text input | Plain `.txt` files (patient notes, prescriptions, discharge summaries) |
| Output | Interactive terminal conversation with history; single-question mode via `--question` |
| BiomedCLIP/BioBERT | Not used (requires HF downloads, blocked on your network); mentioned in report as alternatives (rule 8j) |
| Env | pip + venv, Python 3.12+ |
| Keys | `GROQ_API_KEY` for text LLM; Ollama for vision (local, no key) |

### Why this approach satisfies rule 5 ("at least two LLMs")

| Model | Type | Role | Justification |
|-------|------|------|---------------|
| Groq `openai/gpt-oss-20b` | Text LLM | Medical text understanding, entity extraction, conversation, follow-up | Strong reasoning for medical QA; handles context from patient notes |
| Ollama `llava` | Vision-language model | Analyses medical images, describes findings | Multimodal model that accepts image+text input; runs locally |

The brief lists BiomedCLIP and BioBERT. We use `llava` instead because it's a multimodal LLM (not just
an encoder), it generates natural language descriptions (not just embeddings), and it downloads from
Ollama (not blocked by your network). Report should mention BiomedCLIP as an alternative (rule 8j).

### Medical disclaimer

This is an educational project. The assistant must include a disclaimer: "This is an AI tool for
educational purposes only. It does not provide medical diagnosis. Consult a healthcare professional."
Add this at the start of every conversation and in every response.

---

## 1. Pipeline overview

```
                    ┌──────────────────────────────────────────────┐
                    │              INPUT                           │
                    │  --image xray.png  --text notes.txt          │
                    └──────────┬──────────────────┬────────────────┘
                               │                  │
                               ▼                  ▼
                    ┌──────────────────┐  ┌───────────────────┐
                    │  image_analyzer  │  │  text_processor    │
                    │  (Ollama llava)  │  │  (Groq text LLM)  │
                    │  → image desc    │  │  → extracted info  │
                    └────────┬─────────┘  └────────┬──────────┘
                             │                     │
                             ▼                     ▼
                    ┌──────────────────────────────────────────┐
                    │          conversation_engine              │
                    │  (Groq text LLM + conversation history)  │
                    │  Combines: image analysis + text info     │
                    │  + user question → medical response       │
                    └──────────────────┬───────────────────────┘
                                       │
                                       ▼
                              Terminal conversation
                              (with follow-up questions)
```

**Key idea:** The vision model (llava) **describes** the image in natural language. That description is then
fed to the text LLM as context, along with patient notes and the user's question. The text LLM does the
reasoning and generates the response. This is called **vision-language chaining**.

---

## 2. File layout (flat, rule 8e)

```
Capstone_Project-CS04/
  README.md  requirements.txt  IMPLEMENTATION_GUIDE.md  .gitignore
  tests/                      # not submitted
  data/                       # all input files (images + patient notes); ../data/<file> from Codebase/
  Codebase/
    main.py            # CLI entry: argparse + orchestration
    config.py          # provider/model defaults, key resolution
    llm_provider.py    # get_llm() factory for text LLM (from CS01)
    image_analyzer.py  # Ollama vision model: image → description
    text_processor.py  # extract medical entities from patient text
    conversation.py    # conversation engine with history
    prompts.py         # all prompt templates (medical-specific)
    chat_history.py    # conversation history management
    execution.txt      # already created
  Report/              # final PDF
```

---

## 3. Phases (build in this order)

| Phase | Files | Checkpoint |
|-------|-------|-----------|
| 1 Setup | venv, install, Ollama pull llava | `ollama run llava "describe this"` works |
| 2 Config + LLM provider | `config.py`, `llm_provider.py` | `get_llm("groq",...)` answers a prompt |
| 3 Image analyzer | `image_analyzer.py` | Describe a sample X-ray image |
| 4 Text processor | `text_processor.py`, `prompts.py` | Extract entities from patient notes |
| 5 Chat history | `chat_history.py` | Add/retrieve messages, format for LLM |
| 6 Conversation engine | `conversation.py`, `prompts.py` | Multi-turn QA combining image + text |
| 7 CLI | `main.py` | `execution.txt` commands work |
| 8 Tests + Report | `tests/`, `Report/` | pytest green, PDF ≤3 pages |

---

## Phase 1 — Setup

```bash
cd Capstone_Project-CS04
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llava          # ~4.7GB, multimodal vision model
# Optional larger model (better quality, needs more RAM):
# ollama pull llava:13b
```

Verify:
```bash
python -c "import langchain_core, PIL; print('ok')"
ollama run llava "What do you see?" --images ./data/sample.png
```

If `ollama run llava --images` doesn't work (older Ollama version), update Ollama: `brew upgrade ollama`.

---

## Phase 2 — Config and LLM provider

Copy `llm_provider.py` from CS01 (identical, including `list_models()`). Adapt `config.py`:

```python
# config.py
import os

DEFAULT_PROVIDER = "groq"   # text LLM default (Groq, since Ollama is used for vision)
PROVIDERS = ["ollama", "groq", "openai", "huggingface"]

DEFAULT_MODELS = {
    "ollama":      {"text": "llama3.2:3b",       "vision": "llava"},
    "groq":        {"text": "openai/gpt-oss-20b", "vision": "llava"},  # vision always Ollama
    "openai":      {"text": "gpt-4o-mini",        "vision": "llava"},
    "huggingface": {"text": "google/gemma-3-1b-it","vision": "llava"},
}

MEDICAL_DISCLAIMER = (
    "⚕️ DISCLAIMER: This is an AI tool for educational purposes only. "
    "It does NOT provide medical diagnosis. Always consult a qualified healthcare professional."
)

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN"}

def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """Resolve text LLM key."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key
```

Note: the **vision model is always Ollama** (local), regardless of `--provider`. The `--provider` flag
only changes the text LLM. This is because Groq/OpenAI don't have medical vision models, and Ollama's
llava runs locally without API keys or network issues.

---

## Phase 3 — Image analyzer (Ollama llava)

### Concept: How vision-language models work

Traditional CLIP-like models (BiomedCLIP) produce **embeddings** — a vector, not text. Useful for
similarity search but not for generating a description.

LLaVA (Large Language and Vision Assistant) is a full **vision-language LLM**: it takes an image + text
prompt and generates a natural language response. This is what we need — the user asks "what
abnormalities do you see?" and the model answers in sentences.

### Concept: Ollama's vision API

Ollama supports multimodal models via its chat API. You send the image as base64-encoded data:

```python
# image_analyzer.py
import base64
import logging
from pathlib import Path

from PIL import Image
import ollama

log = logging.getLogger(__name__)

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

def load_image_b64(image_path: str) -> str:
    """Load an image file and return its base64-encoded bytes."""
    p = Path(image_path)
    if not p.is_file():
        raise SystemExit(f"Image not found: {image_path}")
    if p.suffix.lower() not in SUPPORTED_FORMATS:
        raise SystemExit(f"Unsupported image format {p.suffix}. Use: {sorted(SUPPORTED_FORMATS)}")
    return base64.b64encode(p.read_bytes()).decode("utf-8")

def analyze_image(image_path: str, question: str = "Describe this medical image in detail.",
                  model: str = "llava") -> str:
    """Send an image to the Ollama vision model and return its text description.

    The vision model receives the image + a medical-focused prompt and generates
    a natural language description of what it sees.
    """
    img_b64 = load_image_b64(image_path)
    prompt = (
        "You are a medical imaging assistant for educational purposes. "
        "Describe what you observe in this medical image. Note any visible structures, "
        "potential abnormalities, image quality, and imaging modality (X-ray, MRI, CT, etc.). "
        "Be descriptive but cautious — always state that findings should be verified by a radiologist.\n\n"
        f"User question: {question}"
    )
    log.info("Analyzing image with %s ...", model)
    response = ollama.chat(model=model, messages=[{
        "role": "user",
        "content": prompt,
        "images": [img_b64],
    }])
    return response["message"]["content"]
```

### Why use `ollama` Python package instead of `langchain_ollama`?

LangChain's `ChatOllama` doesn't support image inputs natively (as of late 2026). The `ollama` Python
package (`pip install ollama`) talks to the Ollama API directly and supports the `images` field.

Checkpoint:
```python
desc = analyze_image("./data/sample_xray.png")
print(desc)
# Should describe the X-ray (lungs, bones, any visible features)
```

---

## Phase 4 — Text processor (extract medical info from patient notes)

### Concept: Medical entity extraction

Patient notes are unstructured: "Patient John, 55M, presents with persistent cough for 3 weeks,
fever 101°F, history of smoking. Prescribed amoxicillin 500mg TID."

The text LLM extracts structured entities: symptoms, medications, vitals, history, demographics.
This structured info is then used as context for the conversation engine.

```python
# text_processor.py
import logging
from langchain_core.output_parsers import StrOutputParser

from prompts import EXTRACT_MEDICAL_PROMPT

log = logging.getLogger(__name__)

def process_patient_text(llm, text: str) -> str:
    """Extract and summarize medical information from patient notes/prescription text.

    Returns a structured summary (plain text, not JSON — easier for the conversation LLM to consume).
    """
    chain = EXTRACT_MEDICAL_PROMPT | llm | StrOutputParser()
    summary = chain.invoke({"text": text})
    log.info("Extracted medical info (%d chars)", len(summary))
    return summary.strip()
```

```python
# prompts.py (medical entity extraction)
from langchain_core.prompts import ChatPromptTemplate

EXTRACT_MEDICAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a medical information extractor for educational purposes. "
     "Extract and organize the following from the patient text:\n"
     "- Demographics: age, sex, relevant background\n"
     "- Chief complaint / presenting symptoms\n"
     "- Vital signs (if mentioned)\n"
     "- Medical history\n"
     "- Current medications\n"
     "- Lab results or imaging findings (if mentioned)\n"
     "- Diagnosis or working assessment (if stated)\n"
     "Use ONLY information from the text. Mark missing sections as 'Not provided'.\n"
     "Output as a readable summary, not JSON."),
    ("human", "PATIENT TEXT:\n{text}"),
])
```

Checkpoint: pass a sample patient note and print the structured summary.

---

## Phase 5 — Chat history

### Concept: Conversation memory in a terminal app

The output is a "Conversation" (instruction 9d). The LLM must remember prior messages to handle
follow-up questions like "What about the left lung?" after discussing an X-ray.

LangChain has complex memory modules, but for a terminal chat a simple list of `(role, message)` tuples
works. The full history is passed to the LLM on every turn.

```python
# chat_history.py
import json
from pathlib import Path

class ChatHistory:
    """Manages conversation messages for the medical assistant."""

    def __init__(self):
        self.messages: list[dict] = []  # [{"role": "user"/"assistant"/"system", "content": "..."}]

    def add(self, role: str, content: str) -> None:
        """Add a message to history."""
        self.messages.append({"role": role, "content": content})

    def get_messages(self) -> list[dict]:
        """Return all messages (for passing to the LLM)."""
        return self.messages[:]

    def format_for_display(self) -> str:
        """Pretty-print the conversation for the terminal."""
        lines = []
        for m in self.messages:
            if m["role"] == "user":
                lines.append(f"\n👤 You: {m['content']}")
            elif m["role"] == "assistant":
                lines.append(f"\n🤖 Assistant: {m['content']}")
        return "\n".join(lines)

    def save(self, path: str) -> None:
        """Save conversation to a JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.messages, indent=2, ensure_ascii=False))

    def __len__(self) -> int:
        return len(self.messages)
```

Checkpoint: create a `ChatHistory`, add messages, verify `get_messages()` returns them in order.

---

## Phase 6 — Conversation engine

### Concept: Fusing image analysis + text info + user question

The conversation engine is the core of CS04. It takes three sources of context:
1. **Image description** (from llava, Phase 3)
2. **Patient text summary** (from text LLM, Phase 4)
3. **User question** (typed in terminal)

All three are combined into a single prompt for the text LLM, which generates the response.

```python
# prompts.py (conversation)
CONVERSATION_SYSTEM = (
    "You are a multimodal medical assistant for EDUCATIONAL PURPOSES ONLY. "
    "You do NOT provide medical diagnoses. Always recommend consulting a healthcare professional.\n\n"
    "You have access to:\n"
    "{context}\n\n"
    "RULES:\n"
    "1) Answer based ONLY on the provided image analysis and patient information.\n"
    "2) If information is insufficient, say so explicitly.\n"
    "3) Use medical terminology but explain it in plain language.\n"
    "4) For every observation, note the confidence level (clear/likely/uncertain).\n"
    "5) End every response with: 'Please consult a healthcare professional for proper diagnosis.'\n"
    "6) If asked about treatment, provide general educational information only."
)
```

```python
# conversation.py
import logging
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from chat_history import ChatHistory
from config import MEDICAL_DISCLAIMER
from image_analyzer import analyze_image
from prompts import CONVERSATION_SYSTEM
from text_processor import process_patient_text

log = logging.getLogger(__name__)

def build_context(image_desc: str | None, text_summary: str | None) -> str:
    """Build the context block for the conversation system prompt."""
    parts = []
    if image_desc:
        parts.append(f"IMAGE ANALYSIS:\n{image_desc}")
    if text_summary:
        parts.append(f"PATIENT INFORMATION:\n{text_summary}")
    if not parts:
        parts.append("No image or patient text provided. Answer general medical questions only.")
    return "\n\n".join(parts)

def _history_to_messages(system_prompt: str, history: ChatHistory):
    """Convert chat history to LangChain message objects."""
    msgs = [SystemMessage(content=system_prompt)]
    for m in history.get_messages():
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
    return msgs

def ask(llm, question: str, history: ChatHistory, context: str) -> str:
    """Send a question to the text LLM with full conversation history and context.

    Returns the assistant's response text.
    """
    system_prompt = CONVERSATION_SYSTEM.format(context=context)
    history.add("user", question)
    messages = _history_to_messages(system_prompt, history)
    response = llm.invoke(messages)
    answer = response.content
    history.add("assistant", answer)
    return answer

def run_conversation(llm, image_path: str | None, text_path: str | None,
                     vision_model: str = "llava", single_question: str | None = None,
                     save_path: str | None = None):
    """Run the interactive medical conversation loop.

    1) Analyse image (if provided) with the vision model
    2) Process patient text (if provided) with the text LLM
    3) Enter interactive chat (or answer single_question and exit)
    """
    history = ChatHistory()
    print(f"\n{MEDICAL_DISCLAIMER}\n")

    # Phase A: Analyse image
    image_desc = None
    if image_path:
        print("Analysing image...")
        image_desc = analyze_image(image_path, model=vision_model)
        print(f"\n📋 Image analysis:\n{image_desc}\n")

    # Phase B: Process patient text
    text_summary = None
    if text_path:
        from pathlib import Path
        raw = Path(text_path).read_text(encoding="utf-8", errors="ignore")
        print("Processing patient information...")
        text_summary = process_patient_text(llm, raw)
        print(f"\n📋 Patient summary:\n{text_summary}\n")

    context = build_context(image_desc, text_summary)

    # Phase C: Conversation
    if single_question:
        answer = ask(llm, single_question, history, context)
        print(f"\n🤖 {answer}\n")
    else:
        print("Type your questions (type 'quit' to exit, 'history' to see conversation):\n")
        while True:
            try:
                q = input("👤 You: ").strip()
            except EOFError:
                break
            if not q:
                continue
            if q.lower() in ("quit", "exit", "done"):
                break
            if q.lower() == "history":
                print(history.format_for_display())
                continue
            answer = ask(llm, q, history, context)
            print(f"\n🤖 {answer}\n")

    # Save conversation
    if save_path:
        history.save(save_path)
        print(f"Conversation saved to {save_path}")
```

### Concept: Why chain vision + text LLM instead of using one multimodal model?

LLaVA (llava) is multimodal but small (7B). It can describe images but its medical reasoning is limited.
The text LLM (Groq, 20-120B) is much stronger at reasoning, context integration, and conversation.

By chaining: llava describes → text LLM reasons, we get the best of both:
- **llava:** visual understanding (what's in the image)
- **text LLM:** medical reasoning (what it means, correlations with symptoms)

This also satisfies **rule 5** (two distinct LLMs with different roles).

Checkpoint: run a conversation with an X-ray image, ask "What do you see?", then follow up with
"Is this consistent with pneumonia?"

---

## Phase 7 — `main.py` (CLI)

```python
# main.py
import argparse, logging
from config import DEFAULT_MODELS, DEFAULT_PROVIDER, PROVIDERS, resolve_api_key
from llm_provider import get_llm, list_models
from conversation import run_conversation

log = logging.getLogger("med_assistant")

def parse_args():
    ap = argparse.ArgumentParser(description="Multimodal Medical Assistant")
    ap.add_argument("--image", help="medical image file (.png/.jpg)")
    ap.add_argument("--text", help="patient notes/prescription text file (.txt)")
    ap.add_argument("--question", help="single question (non-interactive mode)")
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS,
                    help="text LLM provider (default: groq)")
    ap.add_argument("--text-model", help="override text LLM model")
    ap.add_argument("--vision-model", help="override Ollama vision model (default: llava)")
    ap.add_argument("--api-key", help="text LLM API key")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--save-chat", help="save conversation to JSON file")
    return ap.parse_args()

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models:
        print("\n".join(list_models(a.provider, key))); return
    if not a.image and not a.text:
        raise SystemExit("Provide --image and/or --text (at least one)")
    models = DEFAULT_MODELS[a.provider]
    text_model = a.text_model or models["text"]
    vision_model = a.vision_model or models["vision"]
    log.info("text_llm=%s/%s vision=%s", a.provider, text_model, vision_model)
    text_llm = get_llm(a.provider, text_model, key)
    run_conversation(text_llm, a.image, a.text, vision_model, a.question, a.save_chat)

if __name__ == "__main__":
    main()
```

Checkpoint: every command in `execution.txt` runs.

---

## Phase 8 — Tests and Report

### Tests (offline, fake LLMs)
1. **chat_history:** add messages, verify order, save/load JSON
2. **build_context:** with image only, text only, both, neither
3. **text_processor:** mock LLM, verify output is non-empty string
4. **image_analyzer:** mock `ollama.chat`, verify description returned
5. **config:** missing key → SystemExit

### Report (≤3 pages, 12pt, PDF)
1. Objective and scope
2. Models and justification:
   - Groq text LLM: strong reasoning for medical QA, handles conversation context
   - Ollama llava: multimodal vision-language model, describes medical images in natural language
   - BiomedCLIP/BioBERT: considered but require HF downloads (blocked on network); llava provides
     richer output (descriptions vs embeddings) (rule 8j)
   - OpenCV/pydicom: not needed for PNG/JPEG input; mention as future work for DICOM support
3. Architecture: vision-language chaining (llava describes → text LLM reasons)
4. Medical entity extraction prompt design
5. Conversation flow: history management, follow-up handling
6. Results: sample conversations with medical images (screenshots), multi-turn examples
7. Limitations and ethics: not for real diagnosis, hallucination risk, image quality dependency
8. Medical disclaimer policy

---

## Advanced concepts reference

### A. Vision-Language Chaining vs End-to-End Multimodal

| Approach | How | Pros | Cons |
|----------|-----|------|------|
| **End-to-end** (GPT-4V, Gemini) | One model sees image+text, generates answer | Simpler, can reason about image details directly | Needs a large multimodal model; can't swap components |
| **Chaining** (our approach) | Vision model describes → text LLM reasons | Use best model for each task; vision model is local; text LLM is stronger | Description may lose visual details; two model calls per turn |

We use chaining because:
- llava is free and local (no API key, no network issues)
- Groq's text models are stronger at medical reasoning than llava alone
- Two distinct LLMs satisfy rule 5 clearly

### B. Medical image modalities

| Modality | File format | What llava sees |
|----------|-------------|-----------------|
| X-ray (chest, bone) | PNG/JPEG | Bones, lung fields, heart silhouette, devices |
| MRI | PNG/JPEG (exported) | Soft tissue contrast, brain structures |
| CT scan | PNG/JPEG (slice) | Cross-sectional anatomy |
| Pathology | PNG/JPEG | Tissue structure, cell patterns |
| Dermoscopy | PNG/JPEG | Skin lesion features |

llava is a general vision model, not medically trained. It can identify basic structures but
may miss subtle pathology. This is a known limitation — state it in the report.

### C. Where to get sample medical images (testing only, never submitted)

- **NIH Chest X-ray dataset:** search Kaggle for "NIH Chest X-rays" or "CheXpert" — PNG X-rays with labels
- **ISIC Skin Lesion dataset:** dermoscopy images (Kaggle "ISIC 2019")
- **Brain MRI:** Kaggle "Brain MRI Segmentation"
- **Synthetic/educational:** search Google Images for "normal chest X-ray educational" (use only clearly
  educational/public domain images for testing)
- Do NOT use real patient data. All test images should be de-identified public datasets.

### D. Conversation history and context window

Each turn sends the FULL conversation history to the text LLM. With long conversations:
- Groq models have 8K-128K context windows (check with `--list-models`)
- If history grows too long, truncate old messages (keep the system prompt + last N turns)
- The image description and patient summary are in the system prompt, so they persist across turns

```python
# Simple truncation strategy (add to conversation.py if needed)
MAX_HISTORY_TURNS = 20
if len(history) > MAX_HISTORY_TURNS * 2:  # each turn = user + assistant
    history.messages = history.messages[:1] + history.messages[-(MAX_HISTORY_TURNS * 2):]
```

---

## Phase 9 — Brief alignment upgrades (BiomedCLIP, BioBERT, entities, fusion, evaluation)

The project brief names BiomedCLIP/MedCLIP for images, Sentence Transformers (BioBERT/ClinicalBERT) for notes,
entity extraction, cross-modal fusion, evidence-based answers, adaptive follow-up and dynamic triage. Phase 9 adds
them on top of phases 1–8. Files: `schemas.py`, `text_processor.py`, `note_index.py`, `image_tagger.py`,
`fusion.py`, `evaluate.py` (new or rewritten); `prompts.py`, `conversation.py`, `main.py`, `triage.py` (updated).

### 9.1 Structured entities (`schemas.py`, `text_processor.py`)
Concept: ask the LLM for JSON that matches a Pydantic schema, validate, retry with the validation error as the hint,
then **normalise in code** so the LLM cannot change safety-relevant facts.
```python
parser = PydanticOutputParser(pydantic_object=MedicalEntities)
raw = (EXTRACT_ENTITIES_PROMPT | llm | StrOutputParser()).invoke({..., "error_hint": hint})
entities = normalise(parser.parse(_strip_fences(raw)), notes)
# normalise(): 'BID' -> 'twice daily'; vitals replaced by triage.parse_vitals(); lab flag kept only if the
# notes write it on that test's line (grounded_flag); a list 'plan' is joined (schema validator join_text)
```

### 9.2 Semantic search over notes (`note_index.py`)
Concept: split notes into numbered snippets `[N1]..`, embed them with a BioBERT sentence model, retrieve the top-k
per question by cosine similarity. Lexical TF-IDF is the fallback and is also used for **attribution** (matching an
answer sentence to the snippet it restates), because restated facts share words with their source.
```python
model = SentenceTransformer("pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb")
M = model.encode([s.text for s in snippets], normalize_embeddings=True)
q = model.encode([question], normalize_embeddings=True)[0]
top = (M @ q).argsort()[::-1][:k]          # unit vectors -> dot product = cosine
```

### 9.3 BiomedCLIP zero-shot tags (`image_tagger.py`)
Concept: CLIP embeds the image and text labels in one space; softmax over similarities ranks the labels.
```python
model, preprocess = open_clip.create_model_from_pretrained("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
tok = open_clip.get_tokenizer(same_name)
img = model.encode_image(preprocess(image).unsqueeze(0)); txt = model.encode_text(tok(prompts, context_length=256))
probs = (model.logit_scale.exp() * norm(img) @ norm(txt).T).softmax(-1)
```
Lesson learned: multi-class labels confused pediatric pneumonia with cardiomegaly, so the cross-check asks a binary
question driven by the notes: "finding named in the notes" vs "normal" (`verify_finding`).

### 9.4 Fusion, routing, citations, follow-up (`fusion.py`, `prompts.py`, `conversation.py`)
- `cross_check()`: AGREE / CONFLICT / UNCERTAIN lines for modality, finding and age (age < 0.60 = UNCERTAIN).
- `classify_question()`: text / image / multimodal → one prompt template each (`QUERY_INSTRUCTIONS`).
- Evidence blocks carry tags `[IMG] [IMG-Q] [TAG] [N#] [TRIAGE] [CHECK]`; `extract_citations()` checks them.
- `follow_up()`: if the model gives no "Follow-up:" line, ask for the next missing detail (`missing_info()`).
- `add <details>`: appended after `triage.ADDED_MARKER`; newer vitals override older ones → dynamic triage.

### 9.5 Offline evaluation (`evaluate.py`, `python main.py --evaluate`)
Gold labels for the sample files: identifiers, triage levels, 18 paraphrased retrieval questions, attribution
sentences, image modality/finding and image–notes pairs. Measured: de-id 12/12, triage 5/5, retrieval hit@4
BioBERT 94% vs TF-IDF 39%, BiomedCLIP modality 4/4, finding verdicts 3/5.

### 9.6 Models download (first run)
`pip install torch open_clip_torch sentence-transformers`; weights (~1.2 GB) download from the Hugging Face Hub.
Behind a corporate proxy set `HF_ENDPOINT` to the organisation's Hugging Face mirror.

---

## Final checklist before zipping
- [ ] Graded zip: `Codebase/` has only `.py` + `execution.txt` (no sub-directories); no images, patient data, output, keys
- [ ] Medical disclaimer in every conversation start and mentioned in report
- [ ] Docstring/comment on every function
- [ ] `python main.py ...` works from `Codebase/` in a clean venv
- [ ] Two distinct LLMs in default run (Ollama llama3.2:3b text + Ollama llava vision)
- [ ] `Report/` holds only `Report.pdf` (≤3 pages, Times New Roman 12, 1.5 spacing, text only), matching the code
- [ ] Folder named `Capstone_Project-CS04`

Two zips (no tests, `.venv` or `.docx`): `Capstone_Project-CS04.zip` (submission: code, execution.txt,
Report.pdf; no data, rule 6c) and `Capstone_Project-CS04_with_docs.zip` (same plus README.md, IMPLEMENTATION_GUIDE.md
and `data/` with the 9 sample files, parallel to `Codebase/`; run paths are `../data/<file>`).

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
rm -f ~/Desktop/Capstone_Project-CS04.zip ~/Desktop/Capstone_Project-CS04_with_docs.zip
STAGE=$(mktemp -d) && P="$STAGE/Capstone_Project-CS04" && mkdir -p "$P/Codebase" "$P/Report"
cp Capstone_Project-CS04/Codebase/*.py Capstone_Project-CS04/Codebase/execution.txt "$P/Codebase/"
cp Capstone_Project-CS04/Report/Report.pdf "$P/Report/"
(cd "$STAGE" && zip -rq ~/Desktop/Capstone_Project-CS04.zip Capstone_Project-CS04)
cp Capstone_Project-CS04/README.md Capstone_Project-CS04/IMPLEMENTATION_GUIDE.md "$P/"
cp -R Capstone_Project-CS04/data "$P/"
(cd "$STAGE" && zip -rq ~/Desktop/Capstone_Project-CS04_with_docs.zip Capstone_Project-CS04)
unzip -l ~/Desktop/Capstone_Project-CS04.zip; unzip -l ~/Desktop/Capstone_Project-CS04_with_docs.zip
```
