# CS01 — CV Creation using LLMs

Terminal tool that turns unstructured profile data (`.txt`, `.pdf`, `.docx`) into an ATS-friendly CV (DOCX + PDF),
optionally tailored to a job description, with an interactive review loop. No GUI.

Pipeline: `load file → extract (LLM 1) → [parse job description (LLM 1) → tailor (LLM 2)] → review → DOCX + PDF`

- **LLM 1 (extract / job-description parsing):** small, fast model (default Ollama `gemma3:1b`)
- **LLM 2 (tailor / refine):** stronger writing model (default Ollama `llama3.2:3b`)
- **Providers:** **Ollama is the default** (local, free, no API key). `--provider groq`, `--provider openai` or
  `--provider huggingface` switch to a hosted API; the key comes from the environment variable or `--api-key`.
- **Robust parsing:** CV parsing is case-insensitive (file extensions `.PDF`/`.Docx`/`.TXT`, section headings in any
  case/wording, keyword matching ignores case) and all text is unicode-normalised (PDF ligatures such as `ﬁ`/`ﬂ` fixed,
  dashes and smart quotes folded to ASCII).
- **Accuracy:** synonym-aware ATS score (e.g. `caching` matches `redis`) and fact-locking (contact, education,
  achievements, companies, titles and dates are restored from the original after the LLM rewrites; rewritten text
  containing numbers that are not in the original CV is rejected).

Build steps for the code are in `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup (all providers)
Requires Python 3.12+ (`python3 --version`).
```bash
cd "<path>/Capstone_Project-CS01"
python3 -m venv .venv
source .venv/bin/activate          # run this in every new terminal
pip install -r requirements.txt
```

## 2. Prepare input data
All commands below are run from the `Codebase/` folder: `cd Codebase`.

| What | Required | Formats | Where to put it |
|------|----------|---------|-----------------|
| Candidate profile / existing CV | yes | `.txt` (free-form notes), `.pdf`, `.docx` (text, not scanned images); extension case does not matter | `Codebase/input/` (one file per person) |
| Job description | no (needed for tailoring + ATS score) | `.txt`, `.pdf`, `.docx` | `Codebase/jd/` — **never inside `input/`**, or it is treated as a candidate |

```
Codebase/
  input/   rajesh_cv.txt, senior_engineer.txt   <- candidates only
  jd/      walmart-staff-swe.txt                <- job descriptions only
  output/                                       <- generated CVs appear here
```
A good profile contains: name and contact, education (degree, institution, year), each job (title, company, dates, what
you did), skills, projects, achievements. Section headings may be in any case or wording (`SKILLS`, `Technical Skills`,
...). Up to 10,000 characters of each profile are sent to the extraction model (`MAX_INPUT_CHARS` in `config.py`).
Two samples are included: `input/rajesh_cv.txt` and `input/senior_engineer.txt`.

More test data (local testing only, never submitted):
- Job postings: copy any public posting into a `.txt`, or save the page as PDF.
- Profiles: use your own CV or a fictional one (ask any chat LLM for "a fictional unstructured profile for a <role>").
  Public resume datasets (e.g. search Kaggle for "Resume Dataset") may contain real people's data.

---

## 3. Run — pick ONE provider

### Option A: Ollama (default, local, free, no key)
```bash
brew install ollama                # or download from https://ollama.com/download
ollama serve                       # keep running (skip if the Ollama app is already open)
ollama pull gemma3:1b              # extract / JD parsing
ollama pull llama3.2:3b            # tailor / refine
cd Codebase

# 1) Single CV -> tailored CV (DOCX + PDF) with job description
python main.py --input ./input/rajesh_cv.txt --jd ./jd/walmart-staff-swe.txt --output ./output

# 2) Folder of CVs tailored to a job description
python main.py --input ./input --output ./output --jd ./jd/walmart-staff-swe.txt

# 3) Interactive review/refinement loop
python main.py --input ./input/senior_engineer.txt --jd ./jd/walmart-staff-swe.txt --output ./output --review

# 5) Override models per stage
python main.py --input ./input --extract-model gemma3:1b --tailor-model llama3.2:3b
```
(Numbering follows `Codebase/execution.txt`; step 4 is the hosted providers below.)

### Option B: Groq (hosted, free tier, needs key)
1. Create a key at https://console.groq.com/keys. Never paste it into code, chat or git.
2. Set it for this terminal session only (or pass `--api-key <your-key>`):
   ```bash
   export GROQ_API_KEY="<your-key>"
   ```
3. Optional: check which models your account can use (a wrong name gives HTTP 404 `model_not_found`):
   ```bash
   python main.py --provider groq --list-models
   ```
4. Run (defaults: `openai/gpt-oss-20b` for extraction, `openai/gpt-oss-120b` for tailoring):
   ```bash
   python main.py --input ./input/rajesh_cv.txt --jd ./jd/walmart-staff-swe.txt --output ./output --provider groq
   ```

**Groq free tier:** the limit is 8,000 tokens per minute, so occasional `429` (rate limit) / `413` (request too large)
responses followed by automatic retries are expected; the run continues after the wait. `max_tokens` is 4096 so the
reasoning models have room for thinking plus the full JSON output.

### Option C: OpenAI
```bash
export OPENAI_API_KEY="<your-key>"
python main.py --input ./input/rajesh_cv.txt --output ./output --provider openai
```
(Defaults: `gpt-4o-mini` for extraction, `gpt-4o` for tailoring; override with `--extract-model` / `--tailor-model`.)

### Option D: HuggingFace (hosted Inference API)
```bash
export HUGGINGFACEHUB_API_TOKEN="<your-key>"
python main.py --input ./input --provider huggingface
```
Gemma and Llama on HuggingFace are gated: accept the licence on each model page first.

Instead of `export`, you can pass `--api-key <key>`, but that stores the key in your shell history.

---

## 4. Command-line options
| Option | Meaning |
|--------|---------|
| `--input PATH` | a file or a folder of profiles (required) |
| `--output DIR` | where CVs are written (default `./output`) |
| `--jd PATH` | job description file; enables tailoring and the ATS score |
| `--provider NAME` | `ollama` (default), `groq`, `openai`, `huggingface` |
| `--extract-model ID` / `--tailor-model ID` | override the model for each stage |
| `--list-models` | print the models your key can use (groq/openai) and exit |
| `--api-key KEY` | alternative to the environment variable |
| `--retries N` | LLM retries on invalid JSON (default 3) |
| `--temperature X` | sampling temperature (default 0.2) |
| `--review` | interactive review/refine loop |

Default models per provider (`Codebase/config.py`; names change, verify with the provider):

| Provider | Extract | Tailor | Key variable |
|----------|---------|--------|--------------|
| ollama | `gemma3:1b` | `llama3.2:3b` | none |
| groq | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` | `GROQ_API_KEY` |
| openai | `gpt-4o-mini` | `gpt-4o` | `OPENAI_API_KEY` |
| huggingface | `google/gemma-3-1b-it` | `meta-llama/Llama-3.2-3B-Instruct` | `HUGGINGFACEHUB_API_TOKEN` |

## 5. Output
For each input file: `output/<name>_CV.docx` and `output/<name>_CV.pdf`.
With `--jd`, the terminal also prints the ATS keyword score **before and after** tailoring. The score is
case-insensitive and synonym-aware (e.g. `restful apis` matches `rest api`, `nosql` matches `mongodb`). After tailoring
or polishing, fact-locking (`lock_facts` in `tailor.py`) restores contact details, education, achievements and each
job's company/title/dates from the extracted original (rewritten jobs are matched to the originals by company + title;
invented jobs are dropped, missing ones restored). Rewritten job bullets, summary sentences and project descriptions are
kept only if every number in them exists in the original CV; otherwise the original text is kept, and the number of
rejected items is logged. Skills are kept only if supported by the original CV text and are de-duplicated
case-insensitively.

## 6. Review mode (`--review`)
Add `--review` and, after the CV is generated for each file, you get a `review>` prompt. Nothing is written to disk
until you type `done`. With a folder input, the prompt appears once per file.

### 6.1 Commands
| Command | What it does | Uses LLM? |
|---------|--------------|-----------|
| `show` | Prints the current resume as JSON so you can see every section | no |
| `ats` | Prints the ATS keyword score, matched/missing keywords and missing sections. Needs `--jd` | no |
| `edit <section> <instruction>` | The LLM rewrites **only that section** following your instruction | yes (tailor model) |
| `set <section> <text>` | You replace content directly with your own text (formats in 6.3) | no |
| `done` | Finish this file and write the DOCX + PDF (Ctrl-D also finishes) | no |
| anything else | Prints the help text | no |

After each `edit` / `set`, the terminal prints `Updated '<section>'.` plus the new ATS score when `--jd` was given.
If an `edit` fails (invalid LLM output), your resume is unchanged and you can retry.

### 6.2 Sections
| Section | Contains | `edit` | `set` |
|---------|----------|:------:|:-----:|
| `contact` | name, email, phone, location, links | yes | yes |
| `summary` | 2-3 sentence professional summary | yes | yes |
| `education` | list of: degree, institution, year, details | yes | yes |
| `experience` | list of: title, company, start, end, bullets | yes | no |
| `skills` | list of skill names | yes | yes |
| `projects` | list of: name, description, technologies | yes | no |
| `achievements` | list of achievements/certifications | yes | yes |

### 6.3 `set` formats (exact syntax)
Use a `key: value` pair for each field. Only the keys you type are changed; the rest stay as they are.

| Section | Syntax | Example |
|---------|--------|---------|
| `summary` | free text | `set summary Backend engineer with 3 years of Python and SQL experience.` |
| `skills` | comma-separated; **replaces the whole list** | `set skills Python, SQL, Docker, AWS` |
| `achievements` | semicolon-separated; **replaces the whole list** | `set achievements Hackathon winner 2020; AWS Cloud Practitioner` |
| `contact` | keys `name`, `email`, `phone`, `location` (alias `address`), `links` (comma-separated) | `set contact name: Rajesh Kumar Saw email: me@example.com phone: 7205228718 address: Bangalore, India` |
| `education` | keys `degree`, `institution` (aliases `college`, `university`, `school`), `year`, `details`; separate several entries with a pipe character (`\|`); **replaces the whole list** | `set education degree: B.Tech in CS institution: Pune Institute year: 2021 details: CGPA 8.4 \| degree: MBA institution: IIM year: 2024` |

Education with two entries, typed exactly like this (a plain `|` between entries; the backslash above is only table escaping):
```
set education degree: B.Tech in CS institution: Pune Institute year: 2021 details: CGPA 8.4 | degree: MBA institution: IIM year: 2024
```

Tips:
- A value runs until the next `key:` so spaces and commas inside values are fine (`address: Bangalore, India`).
- To change only one contact field: `set contact phone: 9876543210`.
- To change one education entry, retype all entries (the list is replaced).
- `set experience` / `set projects` are not supported; use `edit`.

### 6.4 `edit` examples
```
edit summary make it shorter and mention Python and SQL
edit experience emphasise API design and testing in the most recent role
edit skills move cloud and database skills first
edit projects rewrite the descriptions in one concise line each
edit achievements keep the three most relevant
```
- `edit experience` can only change **bullets**; company, title and dates are restored from the original, and jobs the
  LLM adds or drops are corrected.
- `edit contact`, `edit education` and `edit skills` are **not** fact-locked; the LLM could alter them. For exact
  details (phone, email, degree, year) prefer `set`, and check the result with `show`.
- Be specific in the instruction; the model is told not to invent facts, but small models can still slip.

### 6.5 Typical session
```
review> show
review> ats
ATS keyword score: 55.0%  ...  missing: kubernetes, ci/cd
review> edit skills move docker and aws first
Updated 'skills'.  ATS: 55.0%
review> set contact phone: 7205228718
Updated 'contact'.  ATS: 55.0%
review> edit summary mention API design and CI/CD
review> done
```
ATS score counts only keywords that genuinely appear in your resume text; adding a missing keyword that is not true for the
candidate would be inaccurate, so use the "missing" list to spot real gaps, not to pad the CV.

## 7. Tests (optional, not submitted)
```bash
cd Capstone_Project-CS01 && pytest -q      # 11 tests in tests/, offline, uses fake LLMs
```

## 8. Troubleshooting
| Message | Fix |
|---------|-----|
| `Missing key: pass --api-key or export GROQ_API_KEY` | run `export GROQ_API_KEY="..."` in the same terminal |
| `404 model_not_found` | model not available to your account; run `--list-models` and use one of those |
| `429` / `413` (Groq) | free tier is 8,000 tokens/minute; retries are automatic, otherwise wait a minute and re-run or process fewer files |
| `Connection refused` (Ollama) | start `ollama serve` |
| Ollama `model not found` | `ollama pull <name>` |
| `invalid output after N attempts` | raise `--retries 5`, or use a larger `--extract-model` |
| `Job description file not found` | path is relative to where you run; from `Codebase/` use `./jd/<file>` |
| JD treated as a candidate / extra CVs created | job description files are inside `input/`; move them to `jd/` |
| Empty text from a PDF | scanned/image PDF; OCR is not supported |
| VS Code: "Import could not be resolved" | Command Palette → Python: Select Interpreter → `.venv/bin/python` |

## 9. Security
- API keys come only from environment variables or `--api-key`; there is no `.env` file and no key in code.
- If a key is ever pasted into chat, a file or a screenshot, revoke it in the provider console and create a new one.

## 10. Submission (instructions 6–8)
Build a clean copy; do not zip the working folder (it holds `.venv/`, input data, README, tests).
```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS01"
rsync -a --exclude input --exclude output --exclude "jd*" --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS01/Codebase Capstone_Project-CS01/Report "$STAGE/Capstone_Project-CS01/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS01.zip Capstone_Project-CS01)
unzip -l ~/Desktop/Capstone_Project-CS01.zip     # verify: only .py, execution.txt, Report PDF
```
Upload `~/Desktop/Capstone_Project-CS01.zip`. (Re-running overwrites the zip contents; delete the old zip first if you removed files.)

Checklist:
- Folder name `Capstone_Project-CS01` (confirm whether the brief's `CS[01]` means literal brackets; ask intern2@ai4icps.in)
- `Codebase/`: `main.py`, other `.py` files and `execution.txt` only; no input/output data, `jd*`, `__pycache__/`, keys
- `Report/`: final PDF (≤3 pages, font ≥12), based on the template `Report.docx`
- Every function commented; runs from a terminal with no GUI
- At least two distinct LLMs in the run you describe in the report
