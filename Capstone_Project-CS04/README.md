# CS04 — Multimodal Medical Assistant

Terminal-based assistant (no GUI) that takes a **medical image** (X-ray, MRI, PNG/JPEG or DICOM) and the matching
**patient notes / prescription**, and holds an **evidence-cited conversation** about both, with privacy protection
and rule-based triage. Educational use only: it does not provide a diagnosis.

```
image ──► medical_image (Pillow / pydicom / OpenCV CLAHE)
            ├─► vision LLM ............ general description               [IMG], focused re-checks [IMG-Q]
            └─► BiomedCLIP ............ zero-shot modality/finding/age tags [TAG]
notes ──► deidentify (rules) ─► triage (NEWS2 / WHO IMCI rules)          [TRIAGE]
            ├─► text LLM .............. structured entities (Pydantic, normalised)
            └─► BioBERT encoder ....... numbered note snippets for semantic search [N1] [N2] ...
fusion ─► cross-modal check (rules: notes vs tags) [CHECK] + missing information (follow-up)
chat  ──► question de-identified ─► red-flag screen ─► router (text / image / multimodal)
          ─► retrieve top-k snippets (+ vision re-check) ─► text LLM answer with citations ─► citations verified
```

## Models (brief → implementation)

| Brief asks for | Used here | Role | Runs |
|----------------|-----------|------|------|
| Llama (Ollama) for language | **Text LLM**: Ollama `llama3.2:3b` (default) / Groq `openai/gpt-oss-20b` / OpenAI `gpt-4o-mini` | entity extraction, conversation | Ollama or API |
| (multimodal reasoning) | **Vision LLM**: Ollama `llava` / Groq `qwen/qwen3.8-27b` / OpenAI `gpt-4o` | free-text image description, focused re-checks | Ollama or API |
| BiomedCLIP / MedCLIP | **BiomedCLIP** `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | zero-shot image tags (modality, findings, child/adult) | local CPU |
| Sentence Transformers (BioBERT, ClinicalBERT) | **BioBERT** `pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb` | encodes note snippets for semantic search | local CPU |
| LangChain | prompt templates, output parsers, chat messages | orchestration | – |
| OpenCV & pydicom | DICOM windowing, MONOCHROME1, CLAHE contrast | image pre-processing | local |

BiomedCLIP and BioBERT are optional: if `torch` / `open_clip_torch` / `sentence-transformers` are not installed (or
the weights cannot be downloaded) the assistant continues with the vision LLM only and lexical TF-IDF retrieval.

| `--provider` | Text LLM | Vision LLM | Key |
|--------------|----------|------------|-----|
| `ollama` (default) | `llama3.2:3b` | `llava` | none |
| `groq` | `openai/gpt-oss-20b` | `qwen/qwen3.8-27b` | `GROQ_API_KEY` |
| `openai` | `gpt-4o-mini` | `gpt-4o` | `OPENAI_API_KEY` |
| `huggingface` | `google/gemma-3-1b-it` | `llava` (falls back to Ollama) | `HUGGINGFACEHUB_API_TOKEN` |

---

## 1. One-time setup (Python 3.12+)
```bash
cd Capstone_Project-CS04
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # includes torch, open_clip_torch, sentence-transformers (~1 GB)

# Default provider: Ollama (local, no key)
ollama serve                             # keep running
ollama pull llama3.2:3b                  # text LLM
ollama pull llava                        # vision LLM
```
BiomedCLIP (~0.8 GB) and BioBERT (~0.4 GB) download automatically from the Hugging Face Hub on first use and are
cached in `~/.cache/huggingface`. **Corporate network:** if huggingface.co downloads are blocked, point the Hub client
at your organisation's Hugging Face mirror before running, e.g.
```bash
export HF_ENDPOINT="<your Hugging Face mirror URL>"   # Walmart: Artifactory huggingfaceml remote
export HF_HUB_DISABLE_XET=1
```
If `pip install` is blocked, add `-i <your PyPI mirror>/simple`.

### On VPN vs off VPN
Once BiomedCLIP, its tokenizer and BioBERT are cached, `main.py` sets `HF_HUB_OFFLINE=1` automatically, so the local
models need no network at all (startup log: `Hugging Face Hub offline mode on`).

| Run | On VPN (corporate proxy) | Off VPN |
|-----|--------------------------|---------|
| `--evaluate` | works (~11 s) | works (~11 s, fully offline) |
| Ollama (default) | works | works (localhost, no network) |
| `--provider groq` / `openai` | works if the proxy allows the API | works **after** clearing the corporate proxy variables (below) |
| first model download / `pip install` | via the Artifactory mirrors (`HF_ENDPOINT`, `-i`) | via huggingface.co / pypi.org directly; unset `HF_ENDPOINT` |

Off VPN, proxy variables that point to a corporate proxy (e.g. `http://proxy-...:8080`) make every hosted API call
fail with a connection error. Clear them in that terminal first:
```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY HF_ENDPOINT
export GROQ_API_KEY="<your-key>"
python main.py --image ../data/pneumonia_s1.jpeg --text ../data/patient_pneumonia.txt --provider groq
```
On a new machine, run once with network access (e.g. `python main.py --evaluate`) to cache the models before going offline.

## 2. API keys (only for hosted providers)
```bash
export GROQ_API_KEY="<your-key>"     # or pass --api-key <your-key>; never written in code
```
If `--vision-provider` differs from `--provider`, its key comes from that provider's variable or `--vision-key`.

## 3. Input data (testing only; not in the graded submission zip)

| Input | Format | Purpose |
|-------|--------|---------|
| `--image` | `.png .jpg .jpeg .webp .bmp .dcm` | X-ray, MRI, CT, pathology (DICOM via pydicom) |
| `--text` | `.txt` | Patient notes, prescription, discharge summary |

All input files live in `data/`, parallel to `Codebase/` (from `Codebase/` the paths are `../data/<file>`; `Codebase/`
itself stays flat, rule 8e). They are included only in `Capstone_Project-CS04_with_docs.zip`, never in the graded zip (rule 6c): `pneumonia_s1.jpeg`, `pneumonia_s2.jpeg` (pediatric pneumonia X-rays), `mri_s1.jpg`
(brain tumour), `mri_ns1.jpeg` (normal brain MRI); fictional notes `patient_pneumonia.txt` (4-year-old, matches the
X-ray), `patient_adult_mismatch.txt` (62-year-old, for the mismatch test), `patient_mri.txt`, `patient_notes.txt`
(routine adult, some vitals missing) and `patient_identified.txt` (full of fake identifiers, for the privacy test).
Public image sources: Kaggle "Chest X-Ray Images (Pneumonia)", "NIH Chest X-rays", "Brain MRI Images for Brain Tumor
Detection". Never use real patient data.

---

## 4. Run (from `Codebase/`; same as `execution.txt`)

```bash
# 1) RECOMMENDED: Groq for both LLMs (text openai/gpt-oss-20b, vision qwen/qwen3.8-27b), session saved
export GROQ_API_KEY="<your-key>"          # or --api-key <your-key>
python main.py --image ../data/pneumonia_s1.jpeg --text ../data/patient_pneumonia.txt --provider groq --save-chat ./chat.json

# 2) Same without a key: default local Ollama (llama3.2:3b + llava; lower answer quality on CPU)
python main.py --image ../data/pneumonia_s1.jpeg --text ../data/patient_pneumonia.txt

# 3) Brain MRI + notes
python main.py --image ../data/mri_s1.jpg --text ../data/patient_mri.txt --provider groq

# 4) Cross-modal mismatch: adult notes + pediatric X-ray -> [CHECK] reports CONFLICT
python main.py --image ../data/pneumonia_s1.jpeg --text ../data/patient_adult_mismatch.txt --provider groq

# 5) Text only, with missing vitals -> the assistant asks for them; try: add RR 26, new confusion
python main.py --text ../data/patient_notes.txt --provider groq

# 6) Single question, non-interactive
python main.py --image ../data/pneumonia_s1.jpeg --text ../data/patient_pneumonia.txt --question 'Does the X-ray match the symptoms?' --provider groq

# 7) Offline evaluation (no LLM, no key): de-identification, triage, retrieval, BiomedCLIP, cross-check
python main.py --evaluate
```

Example session (real run, abridged; Ollama llama3.2:3b + llava, `../data/pneumonia_s2.jpeg` + `../data/patient_pneumonia.txt`):
```
📋 Image analysis [IMG]: The image shows a frontal view of a baby's chest. The lungs appear to be clear ...
🏷️  BiomedCLIP tags [TAG]: modality = chest X-ray (1.00); findings: cardiomegaly 0.94, ...; age group: child (0.76)
TRIAGE: PRIORITY - needs review by a clinician today
Method: WHO IMCI child classification = pneumonia, NOT severe (fast breathing and/or chest indrawing, ...)
[retrieval] 28 note snippets indexed with BioBERT embeddings
Cross-modal check [CHECK]:
  - AGREE modality: notes mention chest X-ray; image tagged as chest X-ray (1.00)
  - AGREE finding: notes suggest pneumonia / consolidation; image vs normal = 0.85
  - AGREE age: notes describe a 4-year-old (child); image tagged as child (0.76) - weak signal ...
👤 You: Does the X-ray match the symptoms?
🔍 Re-examining the image for this question...
[evidence] type=multimodal; retrieved N26, N20, N22, N21; cited CHECK, IMG-Q, TAG
🤖 ... The image and notes AGREE on the modality and finding of pneumonia / consolidation ...
👤 You: add SpO2 88% on room air
Updated triage (PRIORITY -> EMERGENCY):  SpO2 88% < 90% (WHO: severe pneumonia)
```
Note how the general vision LLM said "lungs clear" while BiomedCLIP's notes-hypothesis check agreed with the notes:
that disagreement is exactly what the evidence tags make visible.

## 5. Options

| Option | Meaning |
|--------|---------|
| `--image PATH` / `--text PATH` | inputs (at least one) |
| `--question TEXT` | answer one question and exit |
| `--provider NAME` | `ollama` (default), `groq`, `openai`, `huggingface` (text + vision LLM) |
| `--text-model ID` / `--vision-model ID` | override models |
| `--vision-provider NAME` | `ollama`, `groq`, `openai` (default: same as `--provider`) |
| `--api-key KEY` / `--vision-key KEY` | keys (or environment variables) |
| `--tagger auto\|biomedclip\|none` | BiomedCLIP tags (auto = use if available) |
| `--encoder auto\|biobert\|lexical` | note retrieval encoder (auto = BioBERT if available) |
| `--top-k N` | note snippets retrieved per question (default 4) |
| `--enhance` | CLAHE contrast enhancement (OpenCV) before the image models |
| `--save-chat PATH` | save messages + session evidence (triage, tags, entities, citations) as JSON |
| `--evaluate` / `--data-dir DIR` | offline evaluation on the sample data (default `../data`) |
| `--list-models` | models available to your Groq/OpenAI key |

## 6. Chat commands

| Command | Effect |
|---------|--------|
| any question | routed to text / image / multimodal template; answer cites `[N#] [IMG] [IMG-Q] [TAG] [TRIAGE] [CHECK]` |
| `image <question>` | force a focused re-check of the image by the vision LLM |
| `add <details>` | add patient details (e.g. `add RR 26, new confusion`); de-identified, triage re-computed |
| `summary` | extracted entities, BiomedCLIP tags, cross-modal check |
| `triage` / `history` | show triage / conversation |
| `quit` | exit (chat saved with `--save-chat`, also after errors or Ctrl+C) |

## 7. Safety design
- **De-identification before any model:** names, MRN/IDs, phone, email, address, dates, ages > 89 masked by rules
  in notes, chat questions and `add` text; DICOM: only modality/body part/view/sex/age are read from the header.
- **Triage by rules, not the LLM:** NEWS2 (adults), WHO IMCI (children), danger signs with negation handling, red
  flags typed in the chat. The LLM explains the level but cannot change it.
- **Evidence and citations:** every answer must cite its sources; cited tags that are not in the evidence are
  reported. Vital signs in the entities come from the rule parser, not the LLM.
- Disclaimer at session start and appended in code to every answer.

## 8. Tests (not submitted)
```bash
python -m pytest -q tests        # offline: fake LLMs record every input, no API calls
```

## 9. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing key: pass --api-key or export GROQ_API_KEY` | set the key for hosted providers |
| `Connection refused` (Ollama) | start `ollama serve`; `ollama pull llama3.2:3b llava` |
| `404 model_not_found` | `--list-models`, then `--text-model` / `--vision-model` |
| `BiomedCLIP unavailable` / `BioBERT encoder unavailable` | install requirements or set `HF_ENDPOINT`; or `--tagger none --encoder lexical` |
| slow first run | model weights downloading (cached afterwards) |
| `handshake operation timed out` / `Retrying in 8s` for huggingface.co | not a token problem: the Hub checks for updates. Once all models are cached, `main.py` switches to offline mode automatically; before that, `export HF_ENDPOINT=<mirror>` (set `HF_HUB_OFFLINE=0` to force online checks) |
| `Connection error` / `ProxyError` for Groq or OpenAI while off VPN | corporate proxy variables still set: `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY` |
| `Could not reach the Hub ... offline mode is enabled. Using cached commit hash` | harmless: the model was loaded from the local cache |
| model download fails off VPN | `unset HF_ENDPOINT` (the Artifactory mirror is reachable only on VPN) |

## 10. Submission
Two zips are built on the Desktop; neither contains tests, `.venv` or `.docx`:

| Zip | Contents |
|-----|----------|
| `Capstone_Project-CS04.zip` (submit this) | `Codebase/*.py`, `Codebase/execution.txt`, `Report/Report.pdf` (no data, rule 6c) |
| `Capstone_Project-CS04_with_docs.zip` | the same plus `README.md`, `IMPLEMENTATION_GUIDE.md` and `data/` (the 9 sample files) |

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
