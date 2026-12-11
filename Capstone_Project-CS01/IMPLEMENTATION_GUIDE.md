# CS01 — CV Creation using LLMs: Implementation Guide

You write the code; this guide gives concepts, file layout, key snippets, and checkpoints.
Snippets are focused, not complete. Add comments to every function (rule 8c).

## 0. Scope (confirmed decisions)
| Topic | Decision |
|-------|----------|
| Structure | Flat `Codebase/`, only `.py` + `execution.txt`, CLI only, no GUI |
| Extra files | `README.md`, `requirements.txt`, `tests/` live in project root, outside `Codebase/` |
| Providers | `ollama` (default), `groq`, `openai`, `huggingface` (hosted Inference API) |
| LLM 1 (extract / JD parse) | Gemma — small, fast, structured extraction |
| LLM 2 (tailor / refine) | Llama — better writing and instruction following |
| Frameworks | LangChain (LLM + prompts + parsing), LlamaIndex (document loading) |
| Input | `.txt`, `.pdf`, `.docx` — one file or a folder; optional JD `.txt` |
| Output | DOCX (python-docx) + PDF (reportlab) per input |
| Review | Terminal loop (`--review`) |
| Env | pip + venv, Python 3.12+ |
| Keys | env var or `--api-key`; never in code, no `.env` inside `Codebase/` |

ResumeLM is a Next.js app, not a Python library. We borrow its ideas only (ATS-friendly single column, keyword match). Say this in the report (rule 8j allows alternatives).

## 1. Pipeline
```
input file(s) ──► document_loader ──► extractor (Gemma) ──► ResumeData (JSON)
                                                            │
job description ──► jd_parser (Gemma) ──► JobDescription ───┤
                                                            ▼
                                              tailor (Llama) ──► tailored ResumeData
                                                            ▼
                                  ats (keyword score) ◄──► reviewer loop (Llama refine)
                                                            ▼
                                              cv_writer ──► CV.docx + CV.pdf
```

## 2. File layout (flat, rule 8e)
```
Capstone_Project-CS01/
  README.md  requirements.txt  IMPLEMENTATION_GUIDE.md
  tests/                      # you create; not submitted
  Codebase/
    main.py            # CLI entry: argparse + orchestration
    config.py          # provider/model defaults, key resolution
    llm_provider.py    # get_llm(): one factory for all providers
    schemas.py         # Pydantic models
    prompts.py         # all prompt templates
    document_loader.py # LlamaIndex loading
    llm_utils.py       # structured_call(): parse + validate + retry
    extractor.py       # profile text -> ResumeData       (Gemma)
    jd_parser.py       # JD text -> JobDescription        (Gemma)
    tailor.py          # ResumeData + JD -> tailored      (Llama)
    ats.py             # deterministic keyword score
    cv_writer.py       # DOCX + PDF
    reviewer.py        # interactive refine loop          (Llama)
    execution.txt      # already created
  Report/              # final PDF
```

## 3. Phases (build in this order; run each checkpoint)
| Phase | Files | Checkpoint |
|-------|-------|-----------|
| 1 Setup | venv, Ollama, pulls | `ollama run gemma3:1b "hi"` replies |
| 2 Config + provider factory | `config.py`, `llm_provider.py` | `get_llm("ollama", ...)` answers a prompt |
| 3 Schemas | `schemas.py` | Invalid dict raises, `None` is coerced |
| 4 Loader | `document_loader.py` | Prints text of txt/pdf/docx |
| 5 Structured calls + extraction | `llm_utils.py`, `prompts.py`, `extractor.py` | Valid `ResumeData` JSON from sample |
| 6 JD parsing | `jd_parser.py` | `JobDescription` JSON |
| 7 Tailoring | `tailor.py` | Bullets reordered/reworded, no new facts |
| 8 ATS score | `ats.py` | Score + missing keywords |
| 9 Writers | `cv_writer.py` | DOCX opens, PDF opens |
| 10 Review loop | `reviewer.py` | Edit a section from the terminal |
| 11 CLI | `main.py` | `execution.txt` commands work |
| 12 Tests + Report | `tests/`, `Report/` | `pytest` green, PDF ≤3 pages |

---

## Phase 1 — Setup
Follow `README.md` §2. Verify:
```bash
python3 -c "import langchain_core, llama_index.core, docx, reportlab; print('ok')"
```
Common error: wheels fail on Python 3.13 → create venv with `python3.12`.

## Phase 2 — Config and provider factory
**Concept:** every provider is a LangChain chat model with the same `.invoke()` interface, so the pipeline never knows which provider is running.

`config.py`
```python
import os

DEFAULT_PROVIDER = "ollama"
# NOTE: verify names against each provider's current model list; they change.
DEFAULT_MODELS = {
    "ollama":      {"extract": "gemma3:1b",               "tailor": "llama3.2:3b"},
    "groq":        {"extract": "llama-3.1-8b-instant",    "tailor": "llama-3.3-70b-versatile"},  # Groq has no Gemma
    "openai":      {"extract": "gpt-4o-mini",             "tailor": "gpt-4o-mini"},
    "huggingface": {"extract": "google/gemma-3-1b-it",    "tailor": "meta-llama/Llama-3.2-3B-Instruct"},
}
KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY",
           "huggingface": "HUGGINGFACEHUB_API_TOKEN"}

def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    """--api-key wins, else environment variable. Ollama needs none."""
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV[provider])
    if not key:
        raise SystemExit(f"Missing key: pass --api-key or export {KEY_ENV[provider]}")
    return key
```
Rule 5 caveat: with `openai` both stages share one model. For two distinct LLMs pass e.g. `--tailor-model gpt-4o` (or any second model).

`llm_provider.py`
```python
from langchain_core.language_models.chat_models import BaseChatModel

def get_llm(provider: str, model: str, api_key: str | None, temperature: float = 0.2) -> BaseChatModel:
    """Return a chat model for the chosen provider."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        # num_ctx: default context is small; CVs need more. format="json" helps small models.
        return ChatOllama(model=model, temperature=temperature, num_ctx=8192)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature, api_key=api_key)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
    if provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        endpoint = HuggingFaceEndpoint(repo_id=model, task="text-generation",
                                       huggingfacehub_api_token=api_key,
                                       temperature=max(temperature, 0.01),
                                       max_new_tokens=1024)
        return ChatHuggingFace(llm=endpoint)
    raise ValueError(f"Unknown provider: {provider}")
```
Lazy imports mean unused providers need not be importable.
Checkpoint: `get_llm("ollama","gemma3:1b",None).invoke("Say hi").content`.
Errors: HF 403/404 → gated model licence not accepted, or model not served on hosted API.

## Phase 3 — Schemas
**Concept:** one typed contract between all stages. Tiny models often return `null` or wrong types; coerce before validating.

`schemas.py`
```python
from pydantic import BaseModel, Field, field_validator

class _Base(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def none_to_default(cls, v, info):
        """Small LLMs emit null for empty fields; fall back to the field's own default."""
        if v is None:
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return v

class Contact(_Base):
    name: str = ""; email: str = ""; phone: str = ""; location: str = ""
    links: list[str] = Field(default_factory=list)

class Education(_Base):
    degree: str = ""; institution: str = ""; year: str = ""; details: str = ""

class Experience(_Base):
    title: str = ""; company: str = ""; start: str = ""; end: str = ""
    bullets: list[str] = Field(default_factory=list)

class Project(_Base):
    name: str = ""; description: str = ""; tech: list[str] = Field(default_factory=list)

class ResumeData(_Base):
    contact: Contact = Field(default_factory=Contact)
    summary: str = ""
    education: list[Education] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)

class JobDescription(_Base):
    title: str = ""
    requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
```
Tip: `get_default(call_default_factory=True)` works for `""`, lists and nested models alike. `null` items *inside* a list still fail validation and trigger a retry.
Checkpoint: `ResumeData.model_validate({"summary": None, "skills": None})` works.

## Phase 4 — Document loading (LlamaIndex)
**Concept:** `SimpleDirectoryReader` picks a reader by extension. PDF needs `pypdf`, DOCX needs `docx2txt` (both in requirements).

`document_loader.py`
```python
from pathlib import Path
from llama_index.core import SimpleDirectoryReader

SUPPORTED = {".txt", ".pdf", ".docx"}

def list_inputs(path: str) -> list[Path]:
    """A file -> [file]; a folder -> all supported files, sorted."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"No supported files in {path}")
    return files

def load_text(file: Path) -> str:
    """Load ONE file as plain text (PDFs return one Document per page -> join)."""
    docs = SimpleDirectoryReader(input_files=[str(file)]).load_data()
    text = "\n".join(d.text for d in docs).strip()
    if not text:
        raise ValueError(f"No text extracted from {file.name} (scanned PDF?)")
    return text
```
Use `input_files=[...]` per file so each CV is processed separately (not the whole folder mixed).
Checkpoint: print the first 300 chars of a txt, a pdf, a docx.

## Phase 5 — Structured calls and extraction (Gemma)
**Concept:** a 1B model breaks JSON often (markdown fences, trailing commas, wrong keys). Strategy: ask with schema instructions → strip fences → validate with Pydantic → on failure retry, feeding the error back.

`llm_utils.py`
```python
import re
from typing import TypeVar
from pydantic import BaseModel, ValidationError
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.exceptions import OutputParserException

T = TypeVar("T", bound=BaseModel)

def _strip_fences(raw: str) -> str:
    """Remove ```json fences and text around the first {...} block."""
    raw = re.sub(r"```(?:json)?", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    return raw[start:end + 1] if start != -1 and end != -1 else raw

def structured_call(llm, prompt, schema: type[T], inputs: dict, retries: int = 3) -> T:
    """Invoke llm with prompt, return a validated `schema` object or raise after retries."""
    parser = PydanticOutputParser(pydantic_object=schema)
    chain = prompt | llm | StrOutputParser()
    error_hint = ""
    for attempt in range(1, retries + 1):
        raw = chain.invoke({**inputs,
                            "format_instructions": parser.get_format_instructions(),
                            "error_hint": error_hint})
        try:
            return parser.parse(_strip_fences(raw))
        except (ValidationError, OutputParserException) as exc:
            error_hint = f"Your previous output was invalid: {str(exc)[:300]}. Return ONLY valid JSON."
    raise RuntimeError(f"{schema.__name__}: invalid output after {retries} attempts")
```
`prompts.py` (extraction + anti-hallucination rule)
```python
from langchain_core.prompts import ChatPromptTemplate

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You extract structured resume data. Use ONLY information present in the text. "
     "Never invent employers, dates, degrees, numbers or skills. "
     "Use empty strings/lists for missing fields. Output JSON only.\n{format_instructions}"),
    ("human", "Extract: name, contact, education, experience, skills, projects, achievements.\n\n"
              "TEXT:\n{text}\n\n{error_hint}"),
])
```
`extractor.py`
```python
def extract_resume(llm, text: str, retries: int = 3) -> ResumeData:
    """Gemma stage: unstructured text -> ResumeData."""
    return structured_call(llm, EXTRACT_PROMPT, ResumeData, {"text": text}, retries)
```
Checkpoint: print `resume.model_dump_json(indent=2)`; compare with source for hallucinations.
Errors: JSON truncated → raise `num_ctx`; very long input → trim to first ~6000 chars.

## Phase 6 — Job description parsing (Gemma)
Same pattern with `JD_PROMPT` ("Extract title, requirements, responsibilities and 10–20 ATS keywords: skills, tools, technologies. Use only the posting text") and `JobDescription`.
```python
def parse_jd(llm, jd_text: str, retries: int = 3) -> JobDescription:
    return structured_call(llm, JD_PROMPT, JobDescription, {"text": jd_text}, retries)
```
JD is optional: when `--jd` is absent skip phases 6–8 tailoring and score.

## Phase 7 — Tailoring (Llama)
**Concept:** rewrite, don't fabricate. Llama gets the structured resume + JD and returns the same schema.
```python
TAILOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a resume writer optimising for ATS. Rewrite the resume to fit the job.\n"
     "RULES: 1) Keep every fact true: do NOT add employers, titles, dates, degrees, metrics or skills "
     "not in the resume. 2) Reorder bullets/skills by relevance. 3) Use job keywords ONLY where "
     "the resume already supports them. 4) Strong action verbs, concise bullets. "
     "5) Write a 2-3 sentence summary. Output JSON only.\n{format_instructions}"),
    ("human", "RESUME JSON:\n{resume}\n\nJOB JSON:\n{job}\n\n{error_hint}"),
])

def tailor_resume(llm, resume: ResumeData, jd: JobDescription, retries=3) -> ResumeData:
    return structured_call(llm, TAILOR_PROMPT, ResumeData,
                           {"resume": resume.model_dump_json(), "job": jd.model_dump_json()}, retries)
```
Safety net (recommended): after tailoring, assert contact, company names, institutions and dates equal the original; if not, overwrite them from the original.
```python
def lock_facts(original: ResumeData, tailored: ResumeData) -> ResumeData:
    tailored.contact = original.contact
    tailored.education = original.education
    for o, t in zip(original.experience, tailored.experience):
        t.title, t.company, t.start, t.end = o.title, o.company, o.start, o.end
    return tailored
```
Without JD, optionally call Llama with a "polish only" prompt (summary + bullet wording).

## Phase 8 — ATS score (deterministic, no LLM)
**Concept:** ATS tools mostly match keywords. A plain keyword-match is explainable and testable.
```python
import re
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#. ]", " ", s.lower())

def ats_report(resume: ResumeData, jd: JobDescription) -> dict:
    """Score = % of JD keywords found in resume text."""
    text = _norm(resume.model_dump_json())
    kws = {k.strip().lower() for k in jd.keywords if k.strip()}
    matched = sorted(k for k in kws if _norm(k).strip() in text)
    missing = sorted(kws - set(matched))
    score = round(100 * len(matched) / len(kws), 1) if kws else 0.0
    return {"score": score, "matched": matched, "missing": missing}
```
Extra: compute the score before and after tailoring and print both (good for the report).
Optional improvement: also check structure (has email, phone, experience section).
Checkpoint: unit test with a hand-made resume/JD.

## Phase 9 — Writers (DOCX + PDF)
**Concept:** ATS-friendly = single column, standard headings (Summary, Experience, Education, Skills, Projects), no tables/images.

`cv_writer.py` — DOCX
```python
from docx import Document
from docx.shared import Pt

def write_docx(r: ResumeData, path: str) -> None:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading(r.contact.name or "Name", 0)
    doc.add_paragraph(" | ".join(x for x in [r.contact.email, r.contact.phone, r.contact.location, *r.contact.links] if x))
    if r.summary:
        doc.add_heading("Summary", 1); doc.add_paragraph(r.summary)
    if r.experience:
        doc.add_heading("Experience", 1)
        for e in r.experience:
            p = doc.add_paragraph(); p.add_run(f"{e.title} — {e.company}").bold = True
            doc.add_paragraph(f"{e.start} – {e.end}")
            for b in e.bullets:
                doc.add_paragraph(b, style="List Bullet")
    # education, skills (comma-joined), projects, achievements — same pattern
    doc.save(path)
```
PDF with reportlab Platypus
```python
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
from xml.sax.saxutils import escape

def write_pdf(r: ResumeData, path: str) -> None:
    styles = getSampleStyleSheet(); story = []
    story.append(Paragraph(escape(r.contact.name), styles["Title"]))
    story.append(Paragraph("Experience", styles["Heading2"]))
    for e in r.experience:
        story.append(Paragraph(f"<b>{escape(e.title)}</b> — {escape(e.company)}", styles["Normal"]))
        story.append(ListFlowable([ListItem(Paragraph(escape(b), styles["Normal"])) for b in e.bullets],
                                  bulletType="bullet"))
        story.append(Spacer(1, 6))
    SimpleDocTemplate(path, pagesize=A4).build(story)
```
Always `escape()` LLM text — `&`, `<` break reportlab. Import `A4` from `reportlab.lib.pagesizes`.
Tip: build a section list once (title + lines) and render it with both writers to avoid duplication.
Output name: `<input stem>_CV.docx / .pdf`.
Checkpoint: open both files.

## Phase 10 — Review loop (Llama)
**Concept:** the user types natural-language feedback for a section; Llama rewrites only that part; ATS score updates.
```
Commands:  show | ats | edit <section> <instruction> | done
Example :  edit summary make it shorter and mention Python
```
```python
REFINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Update ONLY the requested section of the resume JSON per the instruction. "
               "Do not add unsupported facts. Return the full resume JSON.\n{format_instructions}"),
    ("human", "SECTION: {section}\nINSTRUCTION: {instruction}\nRESUME:\n{resume}\n\n{error_hint}"),
])

def review_loop(llm, resume, jd=None, retries=3) -> ResumeData:
    while True:
        cmd = input("review> ").strip()
        if cmd == "done": return resume
        if cmd == "show": print(resume.model_dump_json(indent=2))
        elif cmd == "ats" and jd: print(ats_report(resume, jd))
        elif cmd.startswith("edit "):
            _, section, *rest = cmd.split(maxsplit=2)
            ... # call structured_call with REFINE_PROMPT, then lock_facts(...)
        else: print("show | ats | edit <section> <instruction> | done")
```
Validate `section` against `ResumeData.model_fields`. Allow also "manual edit": user supplies replacement text for `summary`.
Batch runs skip review unless `--review` is set.

## Phase 11 — `main.py` (CLI)
```python
import argparse
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser(description="CV creation using LLMs")
    ap.add_argument("--input", required=True, help="file or folder (.txt/.pdf/.docx)")
    ap.add_argument("--output", default="./output")
    ap.add_argument("--jd", help="job description .txt (optional)")
    ap.add_argument("--provider", default="ollama", choices=["ollama","groq","openai","huggingface"])
    ap.add_argument("--extract-model"); ap.add_argument("--tailor-model")
    ap.add_argument("--api-key", help="or set the provider env variable")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--review", action="store_true")
    return ap.parse_args()

def main():
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    models = DEFAULT_MODELS[a.provider]
    extract_llm = get_llm(a.provider, a.extract_model or models["extract"], key, a.temperature)
    tailor_llm  = get_llm(a.provider, a.tailor_model  or models["tailor"],  key, a.temperature)
    jd = parse_jd(extract_llm, Path(a.jd).read_text()) if a.jd else None   # parse JD once
    Path(a.output).mkdir(parents=True, exist_ok=True)
    for f in list_inputs(a.input):
        try:
            resume = extract_resume(extract_llm, load_text(f), a.retries)
            if jd:
                original = resume
                resume = lock_facts(original, tailor_resume(tailor_llm, original, jd, a.retries))
            if a.review: resume = review_loop(tailor_llm, resume, jd, a.retries)
            write_docx(resume, f"{a.output}/{f.stem}_CV.docx"); write_pdf(resume, f"{a.output}/{f.stem}_CV.pdf")
        except Exception as exc:          # one bad file must not stop the batch
            print(f"[FAILED] {f.name}: {exc}")

if __name__ == "__main__":
    main()
```
(Simplify the walrus line when you write it — keep `original = resume` on its own line.)
Use `logging` (INFO) instead of bare prints for stage progress: "Extracting (gemma3:1b)…", "Tailoring (llama3.2:3b)…".
Checkpoint: every command in `execution.txt` runs.

## Phase 12 — Tests (project root `tests/`, not submitted) and Report
`tests/conftest.py`
```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "Codebase"))
```
Fake LLM retry test (no model needed):
```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from llm_utils import structured_call
from prompts import EXTRACT_PROMPT
from schemas import ResumeData

def test_retry_recovers_from_bad_json():
    llm = GenericFakeChatModel(messages=iter([AIMessage(content="not json"),
                                              AIMessage(content='```json\n{"summary":"ok"}\n```')]))
    r = structured_call(llm, EXTRACT_PROMPT, ResumeData, {"text": "x"}, retries=2)
    assert r.summary == "ok"
```
Also test: `ats_report` score, `lock_facts` keeps company names, `list_inputs` filters extensions.

**Report (≤3 pages, 12pt, PDF in `Report/`)** — keep in sync with code:
1. Objective and scope
2. Models and justification (Gemma 1B: low latency/RAM for extraction where JSON is constrained; Llama 3.2 3B: better fluency and instruction-following for rewriting; separation of roles; provider switch for portability)
3. Architecture diagram + pipeline stages (extraction, JD parsing, tailoring, ATS, writer, review)
4. Prompt design and hallucination controls (schema + validate/retry, fact locking)
5. ATS scoring method (keyword match; before/after score)
6. Results on your samples (tables/screenshots; no input data shared) and limitations (scanned PDFs, 1B errors)

## Final checklist before zipping
- [ ] `Codebase/` has only `.py` + `execution.txt`; no `input/`, `output/`, `__pycache__/`, keys
- [ ] Docstring/comment on every function
- [ ] `python main.py ...` works from `Codebase/` in a clean venv
- [ ] Two distinct LLMs in default run
- [ ] `Report/` holds the PDF (<=3 pages, 12pt), based on the template `Report.docx`, matching the code
- [ ] Folder named `Capstone_Project-CS01` (confirm `CS01` vs literal `CS[01]`)
- [ ] Build the zip from a clean copy (README section 8), not from the working folder:

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS01"
rsync -a --exclude input --exclude output --exclude "jd*" --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS01/Codebase Capstone_Project-CS01/Report "$STAGE/Capstone_Project-CS01/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS01.zip Capstone_Project-CS01)
unzip -l ~/Desktop/Capstone_Project-CS01.zip     # verify: only .py, execution.txt, Report PDF
```
Upload `~/Desktop/Capstone_Project-CS01.zip`. (Re-running overwrites the zip contents; delete the old zip first if you removed files.) Never zip the working folder directly (it contains `.venv/`, README, `input/`, `output/`).
