# CS02 — CV Sorting using LLMs: Implementation Guide

You write the code; this guide gives concepts, file layout, key snippets, and checkpoints.
Add docstrings/comments to every function (rule 8c).

---

## 0. Scope (confirmed decisions)
| Topic | Decision |
|-------|----------|
| Structure | Flat `Codebase/`, only `.py` + `execution.txt`, CLI only, no GUI |
| Extra files | `README.md`, `requirements.txt`, `tests/` in project root, outside `Codebase/` |
| Reuse from CS01 | Same patterns: `config.py`, `llm_provider.py`, `llm_utils.py`, `document_loader.py`. Self-contained copy (no cross-project imports) |
| Providers | `ollama` (default), `groq`, `openai`, `huggingface` (hosted Inference API) |
| LLM 1 (extract) | Gemma — fast structured extraction of CV + JD fields |
| LLM 2 (score) | Llama — deeper reasoning to score match per requirement + overall + explanation |
| Frameworks | LangChain (LLM + prompts + parsing), LlamaIndex (document loading) |
| Input | Folder of CVs (`.txt`/`.pdf`/`.docx`) + one JD file |
| Output | Ranked table on terminal + JSON file with per-candidate scores and explanations |
| Interactive | Terminal loop: filter, adjust JD, re-rank |
| Env | pip + venv, Python 3.12+ |
| Keys | env var or `--api-key`; never in code |
| pyresparser | Not used (Python 3.13 incompatible, heavy deps); mentioned in report as "alternative considered" (rule 8j) |

---

## 1. How CS02 differs from CS01

| Aspect | CS01 (CV Creation) | CS02 (CV Sorting) |
|--------|-------|-------|
| Input | 1 profile → 1 CV | N CVs + 1 JD → ranked list |
| Core task | Rewrite/tailor a CV | Score/compare CVs against a JD |
| LLM stage 1 | Extract profile → `ResumeData` | Extract each CV → `CandidateData` AND parse JD → `JobRequirements` |
| LLM stage 2 | Tailor/polish writing | Score each candidate against each requirement (0-10) + overall + explanation |
| Deterministic step | ATS keyword overlap | Keyword overlap score (combined with LLM score for final rank) |
| Output | DOCX + PDF | Terminal table + JSON report |
| Review loop | Edit/set sections of one CV | Filter, adjust JD, re-rank the full list |

What you can copy verbatim from CS01:
- `config.py` (rename `tailor` → `score` in `DEFAULT_MODELS`)
- `llm_provider.py` + `list_models()`
- `llm_utils.py` (`structured_call`, `_strip_fences`)
- `document_loader.py` (`list_inputs`, `load_text`)
- The retry + fence-stripping + Pydantic validation pattern

What is new:
- `schemas.py` — different schemas (`CandidateData`, `JobRequirements`, `MatchResult`)
- `prompts.py` — extraction prompt is similar but scoring prompt is entirely new
- `scorer.py` — the core scoring pipeline (LLM + keyword)
- `ranker.py` — combine scores, sort, format table
- `interactive.py` — the refinement loop
- `main.py` — different CLI args and flow

---

## 2. Pipeline overview

```
                                 ┌─────────────────────────────────┐
   cvs/*.pdf ──► document_loader ──► extractor (Gemma) ──► CandidateData[]
                                 │
   jd.txt    ──► document_loader ──► jd_parser  (Gemma) ──► JobRequirements
                                 └─────────────────────────────────┘
                                                │
                                                ▼
                                 ┌─────────────────────────────────┐
                                 │  scorer (Llama)                 │
                                 │  for each candidate:            │
                                 │    LLM scores per requirement   │
                                 │  + keyword overlap score        │
                                 │  → MatchResult per candidate    │
                                 └─────────────────────────────────┘
                                                │
                                                ▼
                                 ┌─────────────────────────────────┐
                                 │  ranker                         │
                                 │  sort by final_score desc       │
                                 │  → ranked table (terminal)      │
                                 │  → results.json (file)          │
                                 └─────────────────────────────────┘
                                                │
                                                ▼
                                 ┌─────────────────────────────────┐
                                 │  interactive loop (optional)    │
                                 │  filter, adjust JD, re-rank     │
                                 └─────────────────────────────────┘
```

---


## 3. File layout (flat, rule 8e)

```
Capstone_Project-CS02/
  README.md  requirements.txt  IMPLEMENTATION_GUIDE.md  .gitignore
  tests/                      # not submitted
  Codebase/
    main.py            # CLI entry: argparse + orchestration
    config.py          # provider/model defaults, key resolution (from CS01, "tailor"→"score")
    llm_provider.py    # get_llm() factory (from CS01)
    schemas.py         # CandidateData, JobRequirements, RequirementScore, MatchResult
    prompts.py         # EXTRACT_CV_PROMPT, PARSE_JD_PROMPT, SCORE_PROMPT
    document_loader.py # LlamaIndex file loading (from CS01)
    llm_utils.py       # structured_call with retry (from CS01)
    extractor.py       # CV text → CandidateData          (Gemma)
    jd_parser.py       # JD text → JobRequirements        (Gemma)
    scorer.py          # candidate + JD → MatchResult      (Llama + keyword)
    ranker.py          # sort, format table, write JSON
    interactive.py     # filter/adjust/re-rank loop
    execution.txt      # already created
  Report/              # final PDF
```

---

## 4. Phases (build in this order)

| Phase | Files | Checkpoint |
|-------|-------|-----------|
| 1 Setup | venv, install, Ollama pulls | `python -c "import langchain_core, llama_index.core"` |
| 2 Config + provider factory | `config.py`, `llm_provider.py` | `get_llm("ollama", ...)` answers a prompt |
| 3 Schemas | `schemas.py` | Invalid dict raises, None coerced |
| 4 Loader | `document_loader.py` | Prints text from txt/pdf/docx |
| 5 Structured calls | `llm_utils.py` | Retry recovers from bad JSON |
| 6 CV extraction | `prompts.py`, `extractor.py` | Valid `CandidateData` JSON from a sample CV |
| 7 JD parsing | `jd_parser.py` | Valid `JobRequirements` JSON |
| 8 Scoring | `scorer.py` | `MatchResult` with per-requirement scores + explanation |
| 9 Ranking + output | `ranker.py` | Sorted table printed, JSON file written |
| 10 Interactive | `interactive.py` | Filter, re-rank work from terminal |
| 11 CLI | `main.py` | `execution.txt` commands work |
| 12 Tests + Report | `tests/`, `Report/` | pytest green, PDF ≤3 pages |

---

## Phase 1 — Setup

```bash
cd Capstone_Project-CS02
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull gemma3:1b && ollama pull llama3.2:3b
```

Verify:
```bash
python -c "import langchain_core, llama_index.core, pydantic; print('ok')"
```

---

## Phase 2 — Config and provider factory

Copy `config.py` and `llm_provider.py` from CS01. Only change in config: rename `"tailor"` to `"score"`.

```python
# config.py — only difference from CS01
DEFAULT_MODELS = {
    "ollama":      {"extract": "gemma3:1b",            "score": "llama3.2:3b"},
    "groq":        {"extract": "llama-3.1-8b-instant", "score": "llama-3.3-70b-versatile"},
    "openai":      {"extract": "gpt-4o-mini",          "score": "gpt-4o-mini"},
    "huggingface": {"extract": "google/gemma-3-1b-it", "score": "meta-llama/Llama-3.2-3B-Instruct"},
}
```

`llm_provider.py` is identical to CS01 (including `list_models()`).

Checkpoint: `get_llm("ollama","gemma3:1b",None).invoke("Say hi").content`

---

## Phase 3 — Schemas

### Concept: Why structured schemas matter more in CS02

In CS01 we extracted one person's data. Here we extract N candidates and score them, so schemas
enforce consistency: every candidate has the same fields, every score is 0–10, every explanation exists.
Without this, comparing candidates is unreliable.

```python
# schemas.py
from pydantic import BaseModel, Field, field_validator

class _Base(BaseModel):
    """Base: coerces None → field default (small LLMs emit null)."""
    @field_validator("*", mode="before")
    @classmethod
    def none_to_default(cls, v, info):
        if v is None:
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return v

class CandidateData(_Base):
    """Structured data extracted from one CV."""
    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    summary: str = ""
    education: list[str] = Field(default_factory=list)       # ["B.Tech CS, PIT, 2021"]
    experience: list[str] = Field(default_factory=list)      # ["SWE at Acme, 2020-2022: built APIs"]
    skills: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    total_years: float = 0.0                                  # estimated years of experience

class JobRequirements(_Base):
    """Structured job posting parsed by the LLM."""
    title: str = ""
    requirements: list[str] = Field(default_factory=list)    # each one is a scorable criterion
    responsibilities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)        # ATS keywords for deterministic match
    min_years: float = 0.0                                    # minimum years of experience mentioned

class RequirementScore(_Base):
    """LLM's score for one requirement against one candidate."""
    requirement: str = ""
    score: int = 0        # 0–10
    evidence: str = ""    # quote or reasoning from the CV that justifies the score

    @field_validator("score", mode="before")
    @classmethod
    def clamp_score(cls, v):
        """Clamp to 0–10; small LLMs sometimes return 11 or -1."""
        try:
            return max(0, min(10, int(v)))
        except (TypeError, ValueError):
            return 0

class MatchResult(_Base):
    """Complete scoring result for one candidate against the JD."""
    candidate_name: str = ""
    source_file: str = ""
    requirement_scores: list[RequirementScore] = Field(default_factory=list)
    llm_overall: int = 0      # 0–10, LLM's holistic assessment
    explanation: str = ""      # LLM's 2-3 sentence summary of fit
    keyword_score: float = 0.0 # deterministic keyword overlap %
    final_score: float = 0.0   # weighted combination
```

### Concept: Why two scores (LLM + keyword)?

| | LLM score | Keyword score |
|---|---|---|
| Understands context ("managed team" = leadership) | yes | no |
| Reproducible (same input → same output) | no (varies per run) | yes |
| Explainable | yes (evidence field) | yes (matched/missing lists) |
| Cheap | no (API call per CV) | yes (string matching) |

Combining them gives the best of both. A good default weight: **70% LLM + 30% keyword**.
This is a design decision you should mention in your report.

```python
# final_score formula
def compute_final(llm_overall: int, keyword_pct: float, llm_weight: float = 0.7) -> float:
    """Weighted combination: LLM score (0-10 → 0-100) and keyword overlap (0-100)."""
    return round(llm_weight * (llm_overall * 10) + (1 - llm_weight) * keyword_pct, 1)
```

Checkpoint: `CandidateData.model_validate({"name": None, "skills": None})` works.

---

## Phase 4 — Document loader

Copy `document_loader.py` from CS01. No changes needed.

The only difference in usage: CS01 loads profiles into `input/`; CS02 loads CVs from `--cvs` and the JD from `--jd`.
Both are still `.txt`/`.pdf`/`.docx` files processed by `load_text()`.

Checkpoint: print text from a sample PDF CV.

---

## Phase 5 — Structured calls (llm_utils.py)

Copy from CS01. No changes.

Checkpoint: `structured_call(fake_llm, prompt, CandidateData, {"text": "x"}, retries=2)` retries on bad JSON.

---

## Phase 6 — CV extraction (Gemma)

### Concept: Extraction prompt for scoring vs. creation

In CS01, we extracted fields to build a CV (we needed bullet-level detail).
In CS02, we extract fields to **compare** against a JD (we need skills, years, certifications and a summary
of experience — not every bullet). Flatter structure = easier for the scoring LLM to process.

```python
# prompts.py
EXTRACT_CV_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You extract structured candidate data from a CV/resume. "
     "Use ONLY information present in the text. Never invent skills, employers, degrees or dates. "
     "Estimate total_years from employment dates (0 if unclear). "
     "For education and experience, write each entry as one concise string. "
     "Output JSON only.\n{format_instructions}"),
    ("human", "CV TEXT:\n{text}\n\n{error_hint}"),
])
```

```python
# extractor.py
def extract_candidate(llm, text: str, retries: int = 3) -> CandidateData:
    """Gemma stage: CV text → CandidateData."""
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
    return structured_call(llm, EXTRACT_CV_PROMPT, CandidateData, {"text": text}, retries)
```

Checkpoint: extract a sample CV and print `candidate.model_dump_json(indent=2)`. Verify skills match the CV.

---

## Phase 7 — JD parsing (Gemma)

### Concept: Turning a JD into scorable requirements

The key insight: the LLM must turn the JD into a **list of concrete, scorable requirements**, not vague
responsibilities. Each requirement becomes one row in the scoring grid.

```python
# prompts.py
PARSE_JD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You parse job postings into structured data. "
     "requirements: list of 5-15 specific, scorable criteria (e.g. '3+ years Python', 'experience with Docker', "
     "'strong SQL knowledge'). Each must be clear enough that a person can be scored 0-10 against it. "
     "keywords: 10-20 short ATS keywords (1-3 words: skills, tools, certifications). "
     "min_years: minimum years of experience mentioned (0 if not stated). "
     "Use ONLY the posting text. Output JSON only.\n{format_instructions}"),
    ("human", "JOB POSTING:\n{text}\n\n{error_hint}"),
])
```

```python
# jd_parser.py
def parse_jd(llm, jd_text: str, retries: int = 3) -> JobRequirements:
    """Gemma stage: JD text → JobRequirements with scorable criteria."""
    return structured_call(llm, PARSE_JD_PROMPT, JobRequirements,
                           {"text": jd_text[:MAX_INPUT_CHARS]}, retries)
```

Checkpoint: print `jd.requirements` — each one should be specific and scorable, not vague.

---

## Phase 8 — Scoring (Llama + keyword)

This is the core of CS02. Two independent scoring methods, then combined.

### 8A: LLM scoring

### Concept: Per-requirement scoring prompt

The scoring prompt gives the LLM:
- The candidate's structured data
- The list of requirements from the JD
- Instructions to score EACH requirement 0–10 with evidence

This is an **assessment** task, not a generation task. The LLM must judge, not create. That's why we use
the stronger model (Llama).

```python
# prompts.py
SCORE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a recruitment assessor. Score how well a candidate matches a job.\n"
     "For EACH requirement, give:\n"
     "  - score (0-10): 0=no evidence, 5=partial match, 10=exceeds requirement\n"
     "  - evidence: a brief quote or fact from the candidate data that justifies the score. "
     "If no evidence, write 'not found in CV'.\n"
     "Then give:\n"
     "  - llm_overall (0-10): holistic fit considering all requirements, experience level and skills\n"
     "  - explanation: 2-3 sentences summarising strengths, gaps, and overall suitability\n"
     "Be fair and consistent. Do NOT invent facts about the candidate.\n"
     "Output JSON only.\n{format_instructions}"),
    ("human", "CANDIDATE:\n{candidate}\n\nJOB REQUIREMENTS:\n{requirements}\n\n{error_hint}"),
])
```

### Concept: Why not score all candidates in one prompt?

Each candidate needs individual attention. If you put 10 CVs in one prompt:
- Context window limit hit easily (N × CV length)
- Later candidates get less attention (lost-in-the-middle problem)
- Scoring is less consistent

So: **one LLM call per candidate**. This means N API calls for N CVs.

```python
# scorer.py — LLM scoring
def score_candidate_llm(llm, candidate: CandidateData, jd: JobRequirements,
                        retries: int = 3) -> MatchResult:
    """Llama stage: score ONE candidate against the JD requirements."""
    # Build a readable requirements list for the prompt
    req_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(jd.requirements))
    result = structured_call(llm, SCORE_PROMPT, MatchResult,
                             {"candidate": candidate.model_dump_json(),
                              "requirements": req_text}, retries)
    result.candidate_name = candidate.name
    return result
```

### 8B: Keyword scoring (deterministic, no LLM)

Same concept as CS01's `ats.py`, adapted for the candidate's extracted data.

```python
# scorer.py — keyword scoring
import re

def keyword_score(candidate: CandidateData, jd: JobRequirements) -> tuple[float, list[str], list[str]]:
    """Deterministic score: % of JD keywords found in the candidate's text."""
    blob = " ".join([
        candidate.summary, " ".join(candidate.skills), " ".join(candidate.experience),
        " ".join(candidate.education), " ".join(candidate.certifications)
    ]).lower()
    keywords = list(dict.fromkeys(k.strip().lower() for k in jd.keywords if k.strip()))
    matched = [k for k in keywords if _word_in(blob, k)]
    missing = [k for k in keywords if k not in matched]
    pct = round(100 * len(matched) / len(keywords), 1) if keywords else 0.0
    return pct, matched, missing

def _word_in(text: str, keyword: str) -> bool:
    """True if keyword appears as a whole word/phrase in text."""
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])", text))
```

### 8C: Combining the scores

```python
# scorer.py
LLM_WEIGHT = 0.7  # make this a constant or CLI flag

def score_candidate(extract_llm, score_llm, text: str, jd: JobRequirements,
                    source_file: str, retries: int = 3) -> MatchResult:
    """Full scoring pipeline for one candidate."""
    candidate = extract_candidate(extract_llm, text, retries)
    result = score_candidate_llm(score_llm, candidate, jd, retries)
    kw_pct, matched, missing = keyword_score(candidate, jd)
    result.source_file = source_file
    result.candidate_name = candidate.name or source_file
    result.keyword_score = kw_pct
    result.final_score = round(
        LLM_WEIGHT * (result.llm_overall * 10) + (1 - LLM_WEIGHT) * kw_pct, 1)
    return result
```

Checkpoint: score one sample CV against a JD. Print the `MatchResult`. Verify:
- Each `RequirementScore` has a 0-10 score and evidence text
- `keyword_score` matches what you see in the CV
- `final_score` is a reasonable number

---

## Phase 9 — Ranking and output

### Concept: Terminal table formatting without external libraries

Python's `str.format()` or f-strings with fixed widths work fine. No need for `tabulate` or `rich`
(fewer dependencies = safer for submission).

```python
# ranker.py
import json
from pathlib import Path

def rank(results: list[MatchResult]) -> list[MatchResult]:
    """Sort candidates by final_score descending."""
    return sorted(results, key=lambda r: r.final_score, reverse=True)

def print_table(ranked: list[MatchResult]) -> None:
    """Print a human-readable ranked table to the terminal."""
    header = f"{'Rank':<5} {'Name':<25} {'Final':<7} {'LLM':<5} {'KW%':<6} {'Top strengths / gaps'}"
    print("\n" + header)
    print("-" * len(header))
    for i, r in enumerate(ranked, 1):
        # First 2 strengths from high-scoring requirements, first gap from low-scoring
        strengths = [s.requirement[:30] for s in r.requirement_scores if s.score >= 7][:2]
        gaps = [s.requirement[:30] for s in r.requirement_scores if s.score <= 3][:1]
        summary = "; ".join(strengths) + (" | GAP: " + gaps[0] if gaps else "")
        print(f"{i:<5} {r.candidate_name[:24]:<25} {r.final_score:<7} "
              f"{r.llm_overall:<5} {r.keyword_score:<6} {summary[:50]}")
    print()

def write_json(ranked: list[MatchResult], path: str) -> None:
    """Write full results with per-requirement details to a JSON file."""
    data = {
        "ranked_candidates": [r.model_dump() for r in ranked],
        "total": len(ranked),
    }
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))

def print_detail(result: MatchResult) -> None:
    """Print detailed per-requirement breakdown for one candidate."""
    print(f"\n--- {result.candidate_name} (final: {result.final_score}, "
          f"LLM: {result.llm_overall}/10, keywords: {result.keyword_score}%) ---")
    print(f"Explanation: {result.explanation}\n")
    for s in result.requirement_scores:
        bar = "█" * s.score + "░" * (10 - s.score)
        print(f"  [{bar}] {s.score:>2}/10  {s.requirement}")
        print(f"         Evidence: {s.evidence}")
    print()
```

### Concept: JSON output structure

```json
{
  "ranked_candidates": [
    {
      "candidate_name": "Alice Engineer",
      "source_file": "alice.pdf",
      "final_score": 78.5,
      "llm_overall": 8,
      "keyword_score": 65.0,
      "explanation": "Strong Python and SQL background...",
      "requirement_scores": [
        {"requirement": "3+ years Python", "score": 9, "evidence": "5 years at Acme building APIs"},
        {"requirement": "Docker experience", "score": 3, "evidence": "not found in CV"}
      ]
    }
  ],
  "total": 5
}
```

Checkpoint: create 2-3 fake `MatchResult` objects, rank them, print the table, write JSON, open the file.

---

## Phase 10 — Interactive mode

### Concept: Terminal-based query refinement

The brief says "users can adjust job criteria or filter by required skills and re-run sorting."
In a terminal (rule 8g), this is a command loop.

```python
# interactive.py
HELP = """Commands:
  rank                             show the ranked table
  detail <rank-number>             show per-requirement breakdown for one candidate
  filter skill <keyword>           keep only candidates with this skill
  filter score <min>               keep only candidates with final_score >= min
  reset                            remove all filters, show full ranking
  adjust <requirement-index> <new> reword a requirement and re-score (re-runs LLM!)
  add <new requirement>            add a requirement and re-score
  remove <requirement-index>       remove a requirement and re-score
  export                           write current ranking to JSON
  done                             exit
"""

def interactive_loop(ranked, jd, extract_llm, score_llm, cv_texts, out_dir, retries):
    """Run the interactive refinement prompt."""
    full = ranked[:]        # keep the unfiltered list
    filtered = ranked[:]    # current view
    print(HELP)
    while True:
        cmd = input("sort> ").strip()
        if cmd == "done": return
        if cmd == "rank": print_table(filtered)
        elif cmd.startswith("detail "):
            idx = int(cmd.split()[1]) - 1
            if 0 <= idx < len(filtered): print_detail(filtered[idx])
        elif cmd.startswith("filter skill "):
            skill = cmd.split(maxsplit=2)[2].lower()
            filtered = [r for r in full if skill in " ".join(...).lower()]  # check candidate skills
        elif cmd.startswith("filter score "):
            min_s = float(cmd.split()[2])
            filtered = rank([r for r in full if r.final_score >= min_s])
        elif cmd == "reset":
            filtered = full[:]
        elif cmd.startswith(("adjust ", "add ", "remove ")):
            # Modify jd.requirements → re-score ALL candidates → update full + filtered
            # This is expensive (N LLM calls); warn the user and ask confirmation
            ...
        elif cmd == "export": write_json(filtered, f"{out_dir}/results.json")
        else: print(HELP)
```

### Concept: Re-scoring after JD changes

When the user adjusts a requirement, **all candidates must be re-scored** because the scoring prompt
includes the full requirements list. This is expensive (N LLM calls). Two strategies:
1. **Re-score all** — accurate but slow for many CVs
2. **Re-score keyword only, keep LLM scores for unchanged requirements** — fast but inconsistent

Recommendation: re-score all, but print a warning first ("This will make N API calls. Continue? y/n").
For the report, mention that caching could reduce re-scoring cost.

Checkpoint: run the loop. `rank`, `detail 1`, `filter skill python`, `reset`, `done`.

---

## Phase 11 — `main.py` (CLI)

```python
# main.py — pseudocode
import argparse, logging
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser(description="CV sorting using LLMs")
    ap.add_argument("--cvs", help="file or folder of CVs (.txt/.pdf/.docx)")
    ap.add_argument("--jd", help="job description file (.txt/.pdf/.docx)")
    ap.add_argument("--output", default="./output")
    ap.add_argument("--provider", default="ollama", choices=PROVIDERS)
    ap.add_argument("--extract-model")
    ap.add_argument("--score-model")           # <-- "score" not "tailor"
    ap.add_argument("--api-key")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--top", type=int, help="show only top N candidates")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--llm-weight", type=float, default=0.7,
                    help="weight for LLM score vs keyword (0.0-1.0, default 0.7)")
    return ap.parse_args()

def main():
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models: print(...); return
    # Build LLMs
    extract_llm = get_llm(a.provider, extract_model, key, a.temperature)
    score_llm   = get_llm(a.provider, score_model,   key, a.temperature)
    # Parse JD once
    jd_text = load_text(Path(a.jd))
    jd = parse_jd(extract_llm, jd_text, a.retries)
    log.info("JD parsed: %d requirements, %d keywords", len(jd.requirements), len(jd.keywords))
    # Score each CV
    files = list_inputs(a.cvs)
    results = []
    for f in files:
        log.info("Scoring %s ...", f.name)
        try:
            result = score_candidate(extract_llm, score_llm, load_text(f), jd, f.name, a.retries)
            results.append(result)
        except Exception as e:
            log.error("[FAILED] %s: %s", f.name, e)
    # Rank, filter, output
    ranked = rank(results)
    if a.min_score > 0:
        ranked = [r for r in ranked if r.final_score >= a.min_score]
    if a.top:
        ranked = ranked[:a.top]
    print_table(ranked)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    write_json(ranked, f"{a.output}/results.json")
    if a.interactive:
        interactive_loop(ranked, jd, extract_llm, score_llm, ..., a.output, a.retries)

if __name__ == "__main__":
    main()
```

Checkpoint: every command in `execution.txt` runs.

---

## Phase 12 — Tests and Report

### Tests (project root `tests/`, not submitted)

```python
# tests/conftest.py — same as CS01
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "Codebase"))
```

Test ideas (all offline, fake LLMs):
1. **Schema validation:** `CandidateData` with nulls, `RequirementScore.clamp_score` with 11, -1, "abc"
2. **Keyword scoring:** known candidate + JD → expected matched/missing lists
3. **Ranking:** 3 MatchResults with known scores → correct order
4. **Final score formula:** `compute_final(8, 60.0, 0.7)` → `0.7*80 + 0.3*60 = 74.0`
5. **Structured call retry:** bad JSON → good JSON on second try
6. **End-to-end with fake LLMs:** fake extract + fake score → ranked list with 2 entries

### Report (≤3 pages, 12pt, PDF in `Report/`)
1. Objective and scope
2. Models and justification
   - Gemma 1B: fast extraction, low RAM, structured output
   - Llama 3.2 3B: better reasoning for scoring, can judge and explain
   - pyresparser: considered but incompatible with Python 3.13 and heavy (spacy+nltk); LlamaIndex is lighter and handles PDF/DOCX natively (rule 8j)
   - Resume Matcher: full app (not a library), but we borrowed its idea of per-requirement scoring
3. Architecture diagram (pipeline figure from section 2)
4. Scoring methodology: dual scoring (LLM + keyword), weighting rationale, per-requirement granularity
5. Prompt design: extraction (anti-hallucination), JD parsing (scorable requirements), scoring (evidence-based)
6. Results on sample CVs (table, screenshots); limitations (LLM score variance, cost per CV)

---

## Advanced concepts reference

### A. LLM-as-a-Judge

CS02's scoring prompt uses the LLM as a **judge** — a well-studied paradigm. Key principles:
- **Rubric in the prompt:** "0=no evidence, 5=partial match, 10=exceeds" reduces score variance
- **Evidence-based:** asking for a quote forces the LLM to ground its score in the CV text
- **Per-criterion:** one score per requirement is more reliable than one holistic score
- **Positional bias:** if you scored candidates in a different order, scores might shift slightly.
  Mitigation: score each candidate independently (separate LLM call), not comparatively

### B. Structured output reliability

Small LLMs (1-3B) break JSON frequently. Strategies stacked in `llm_utils.py`:
1. **Schema in the prompt** (`PydanticOutputParser.get_format_instructions()`)
2. **JSON mode** (Ollama `format="json"`)
3. **Fence stripping** (remove ` ```json ` wrappers)
4. **Retry with error feedback** (validation error goes back into the prompt)
5. **Clamping** (`RequirementScore.clamp_score` fixes out-of-range scores)

### C. Deterministic vs. stochastic scoring

| Property | Keyword match | LLM score |
|----------|---------------|-----------|
| Same input → same output | always | depends on temperature |
| Understands synonyms | no ("Python dev" ≠ "Python developer") | yes |
| Counts years of experience | no | approximately |
| Cost | zero | 1 API call per CV |

Setting `temperature=0.0` makes LLM output *mostly* deterministic but not guaranteed (floating-point
rounding in GPU operations). For reproducibility in the report, run scoring twice and report the variance.

### D. Cost and latency

For N candidates:
- Extract: N calls to Gemma (fast, small tokens)
- JD parse: 1 call to Gemma
- Score: N calls to Llama (slower, more tokens per call because of the requirements list)
- Total: 2N + 1 LLM calls

For 50 CVs with Groq (free tier, ~30 req/min): ~3-4 minutes. With Ollama locally on a laptop: depends on
hardware, typically 10-30 seconds per scoring call on Apple Silicon.

---

## Final checklist before zipping
- [ ] `Codebase/` has only `.py` + `execution.txt`; no CVs, JD files, output, `__pycache__/`, keys
- [ ] Docstring/comment on every function
- [ ] `python main.py ...` works from `Codebase/` in a clean venv
- [ ] Two distinct LLMs in default run (Gemma extracts, Llama scores)
- [ ] `Report/` holds the PDF (≤3 pages, 12pt), based on the template `Report.docx`, matching the code
- [ ] Folder named `Capstone_Project-CS02`

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS02"
rsync -a --exclude cvs --exclude output --exclude "jd*" --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS02/Codebase Capstone_Project-CS02/Report "$STAGE/Capstone_Project-CS02/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS02.zip Capstone_Project-CS02)
unzip -l ~/Desktop/Capstone_Project-CS02.zip
```
