# CS02 — CV Sorting using LLMs

Terminal tool that ranks candidate CVs against a job description using two LLMs: one for extraction, one for scoring.
Outputs a ranked table on the terminal and a detailed JSON report. No GUI.

Pipeline: `load CVs → extract each (LLM 1) → parse JD (LLM 1) → score each CV (LLM 2) + keyword match → rank → output`

- **LLM 1 (extract / JD parse):** small, fast model (default Ollama `gemma3:1b`)
- **LLM 2 (score / explain):** stronger reasoning model (default Ollama `llama3.2:3b`)
- **Providers:** Ollama (default), Groq, OpenAI, HuggingFace (hosted)

Build steps: see `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup
Requires Python 3.12+ (`python3 --version`).
```bash
cd Capstone_Project-CS02
python3 -m venv .venv
source .venv/bin/activate          # run this in every new terminal
pip install -r requirements.txt
```

## 2. Prepare input data
All commands below are run from the `Codebase/` folder: `cd Codebase`.

| What | Required | Formats | Where to put it |
|------|----------|---------|-----------------|
| Candidate CVs | yes | `.txt`, `.pdf`, `.docx` (text, not scanned images) | `Codebase/cvs/` (one file per candidate) |
| Job description | yes | `.txt`, `.pdf`, `.docx` | `Codebase/jd.txt` or any path passed to `--jd` — **not inside `cvs/`** |

```
Codebase/
  cvs/     alice.pdf, bob.docx, ...   <- candidate CVs only
  output/                             <- ranked results appear here
  jd.txt                              <- one job description
```

### Where to get sample CVs and job descriptions (testing only, never submitted)
- **CVs:** search Kaggle for "Resume Dataset" (PDF or CSV format), use your own CV, ask a chat LLM
  ("write 5 fictional resumes for different Python developers as separate text blocks"), or download
  free resume templates filled with fictional data.
- **Job descriptions:** copy any public posting (company careers page, LinkedIn, Indeed) into a `.txt` file.
- Rule 6c: do **not** include any input/output data in the submission zip.

---

## 3. Run — pick ONE provider

### Option A: Ollama (default, local, free, no key)
```bash
brew install ollama                # or https://ollama.com/download
ollama serve                       # keep running (skip if Ollama app is open)
ollama pull gemma3:1b
ollama pull llama3.2:3b
cd Codebase
python main.py --cvs ./cvs --jd ./jd.txt
```

### Option B: Groq (hosted, free tier, needs key)
```bash
export GROQ_API_KEY="<your key>"   # never paste into code or git
python main.py --provider groq --list-models    # check which models your key can use
python main.py --cvs ./cvs --jd ./jd.txt --provider groq \
  --extract-model <model-id> --score-model <model-id>
```

### Option C: OpenAI
```bash
export OPENAI_API_KEY="<your key>"
python main.py --cvs ./cvs --jd ./jd.txt --provider openai
```

### Option D: HuggingFace (hosted Inference API)
```bash
export HUGGINGFACEHUB_API_TOKEN="<your token>"
python main.py --cvs ./cvs --jd ./jd.txt --provider huggingface
```

---

## 4. Command-line options

| Option | Meaning |
|--------|---------|
| `--cvs PATH` | file or folder of candidate CVs (required) |
| `--jd PATH` | job description file (required) |
| `--output DIR` | where `results.json` is written (default `./output`) |
| `--provider NAME` | `ollama` (default), `groq`, `openai`, `huggingface` |
| `--extract-model ID` | model for extraction / JD parsing (Gemma stage) |
| `--score-model ID` | model for scoring / explaining (Llama stage) |
| `--list-models` | print the models your key can use (groq/openai) and exit |
| `--api-key KEY` | alternative to the environment variable |
| `--retries N` | LLM retries on invalid JSON (default 3) |
| `--temperature X` | sampling temperature (default 0.2) |
| `--top N` | show only the top N candidates |
| `--min-score X` | hide candidates with `final_score < X` |
| `--llm-weight X` | weight for LLM score vs keyword (0.0–1.0, default 0.7) |
| `--interactive` | enter the interactive refinement loop after ranking |

Default models per provider (`config.py`; names change — verify with the provider):

| Provider | Extract | Score | Key variable |
|----------|---------|-------|--------------|
| ollama | `gemma3:1b` | `llama3.2:3b` | none |
| groq | `llama-3.1-8b-instant` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| openai | `gpt-4o-mini` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| huggingface | `google/gemma-3-1b-it` | `meta-llama/Llama-3.2-3B-Instruct` | `HUGGINGFACEHUB_API_TOKEN` |

---

## 5. Output

### Terminal
```
Rank  Name                      Final   LLM   KW%    Top strengths / gaps
----------------------------------------------------------------------------------
1     Alice Engineer             78.5    8     65.0   3+ years Python; Docker exp | GAP: Kubernetes
2     Bob Developer              62.0    6     55.0   SQL knowledge | GAP: CI/CD experience
3     Charlie Intern             31.5    3     25.0   GAP: 3+ years Python
```

### JSON file
`output/results.json` contains the full ranking with per-requirement scores, evidence and explanations
for every candidate. See `IMPLEMENTATION_GUIDE.md` section 9 for the JSON structure.

---

## 6. How scoring works

Each candidate gets **two independent scores**, then combined:

| Score | Method | Range | Reproducible? |
|-------|--------|-------|---------------|
| **LLM score** | Llama scores each JD requirement 0–10 with evidence; gives an overall 0–10 | 0–100 (overall × 10) | mostly (depends on temperature) |
| **Keyword score** | deterministic: % of JD keywords found in the CV text | 0–100 | always |

**Final score** = `llm_weight × LLM_score + (1 − llm_weight) × keyword_score`
Default `llm_weight = 0.7`. Change with `--llm-weight`.

---

## 7. Interactive mode (`--interactive`)

After ranking, you get a `sort>` prompt:

| Command | What it does | Re-scores? |
|---------|--------------|------------|
| `rank` | Show the ranked table | no |
| `detail <rank-number>` | Show per-requirement breakdown (scores, evidence) for one candidate | no |
| `filter skill <keyword>` | Keep only candidates whose skills contain this keyword | no |
| `filter score <min>` | Keep only candidates with `final_score >= min` | no |
| `reset` | Remove all filters, show full ranking | no |
| `adjust <req-index> <new text>` | Reword a requirement and re-score all candidates | **yes** (N LLM calls) |
| `add <new requirement>` | Add a requirement and re-score all | **yes** |
| `remove <req-index>` | Remove a requirement and re-score all | **yes** |
| `export` | Write current ranking to `output/results.json` | no |
| `done` | Exit | no |

Commands that re-score (`adjust`, `add`, `remove`) modify the job requirements and call the scoring LLM
for every candidate again. This is slow and costs API calls. The tool will ask for confirmation first.

### Example session
```
sort> rank
sort> detail 1
sort> filter skill python
sort> reset
sort> filter score 50
sort> adjust 3 5+ years of Python backend experience
  Re-scoring 10 candidates... (10 LLM calls). Continue? y
sort> rank
sort> export
sort> done
```

---

## 8. Tests (optional, not submitted)
```bash
cd Capstone_Project-CS02 && pytest -q
```

---

## 9. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing key: pass --api-key or export GROQ_API_KEY` | `export GROQ_API_KEY="..."` in the same terminal |
| `404 model_not_found` | run `--list-models` and use a model from that list |
| `429` / rate limit | wait a minute; with many CVs this is common on the free tier |
| `Connection refused` (Ollama) | start `ollama serve` |
| `invalid output after N attempts` | raise `--retries 5` or use a larger `--extract-model` |
| `No supported files in ...` | check the `--cvs` path; it must contain `.txt`/`.pdf`/`.docx` files |
| JD treated as a candidate | the JD file is inside `cvs/`; move it out |
| Scores vary between runs | set `--temperature 0`; variance is inherent to LLM scoring |
| Scoring is slow (many CVs) | each CV = 2 LLM calls; reduce with `--top 10` or use Groq (faster than local Ollama) |

---

## 10. Security
- API keys come only from environment variables or `--api-key`; never in code.
- If a key is pasted into chat, a file or a screenshot, revoke it and create a new one.

---

## 11. Submission (instructions 6–8)

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS02"
rsync -a --exclude cvs --exclude output --exclude "jd*" --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS02/Codebase Capstone_Project-CS02/Report "$STAGE/Capstone_Project-CS02/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS02.zip Capstone_Project-CS02)
unzip -l ~/Desktop/Capstone_Project-CS02.zip     # verify: only .py, execution.txt, Report PDF
```

Checklist:
- Folder name `Capstone_Project-CS02`
- `Codebase/`: `main.py`, other `.py` files and `execution.txt` only; no CVs, JD, output, `__pycache__/`, keys
- `Report/`: final PDF (≤3 pages, font ≥12)
- Every function commented; runs from a terminal with no GUI
- At least two distinct LLMs in the run described in the report
