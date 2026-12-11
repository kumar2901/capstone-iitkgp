"""CS01 - CV Creation using LLMs. Entry point: parses CLI args and runs the pipeline.

Pipeline: load text -> extract (Gemma) -> [parse JD (Gemma) -> tailor (Llama)] -> review -> DOCX + PDF
"""
import argparse
import logging
from pathlib import Path

from ats import ats_report, format_report
from config import DEFAULT_MODELS, DEFAULT_PROVIDER, PROVIDERS, resolve_api_key
from cv_writer import write_docx, write_pdf
from document_loader import list_inputs, load_text
from extractor import extract_resume
from jd_parser import parse_jd
from llm_provider import get_llm, list_models
from reviewer import review_loop
from tailor import lock_facts, polish_resume, tailor_resume

log = logging.getLogger("cv")


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    ap = argparse.ArgumentParser(description="CV creation using LLMs")
    ap.add_argument("--input", help="file or folder (.txt/.pdf/.docx)")
    ap.add_argument("--list-models", action="store_true",
                    help="print the model IDs your key can use (groq/openai) and exit")
    ap.add_argument("--output", default="./output", help="output folder (default ./output)")
    ap.add_argument("--jd", help="job description file .txt/.pdf/.docx (optional; enables tailoring + ATS score)")
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS)
    ap.add_argument("--extract-model", help="model for extraction / JD parsing (Gemma stage)")
    ap.add_argument("--tailor-model", help="model for tailoring / refinement (Llama stage)")
    ap.add_argument("--api-key", help="API key; or set the provider's environment variable")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--retries", type=int, default=3, help="LLM retries on invalid JSON")
    ap.add_argument("--review", action="store_true", help="interactive review/refine loop")
    return ap.parse_args()


def process_file(file: Path, extract_llm, tailor_llm, jd, out_dir: Path, name: str,
                 retries: int = 3, review: bool = False) -> list[Path]:
    """Run the full pipeline for ONE input file and return the written output paths."""
    log.info("[%s] extracting", file.name)
    resume = extract_resume(extract_llm, load_text(file), retries)
    original = resume
    if jd:
        log.info("[%s] tailoring to job", file.name)
        resume = lock_facts(original, tailor_resume(tailor_llm, original, jd, retries))
        print(f"\n[{file.name}] BEFORE tailoring:\n{format_report(ats_report(original, jd))}")
        print(f"[{file.name}] AFTER tailoring:\n{format_report(ats_report(resume, jd))}\n")
    else:
        log.info("[%s] polishing", file.name)
        resume = lock_facts(original, polish_resume(tailor_llm, original, retries))
    if review:
        print(f"--- Reviewing {file.name} ---")
        resume = review_loop(tailor_llm, resume, jd, retries)
    docx_path, pdf_path = out_dir / f"{name}_CV.docx", out_dir / f"{name}_CV.pdf"
    write_docx(resume, str(docx_path))
    write_pdf(resume, str(pdf_path))
    return [docx_path, pdf_path]


def main() -> None:
    """Resolve models, parse the job description once, then process every input file."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models:
        print("\n".join(list_models(a.provider, key)))
        return
    if not a.input:
        raise SystemExit("--input is required (unless --list-models is used)")
    files = list_inputs(a.input)
    models = DEFAULT_MODELS[a.provider]
    extract_model = a.extract_model or models["extract"]
    tailor_model = a.tailor_model or models["tailor"]
    log.info("provider=%s extract=%s tailor=%s", a.provider, extract_model, tailor_model)
    extract_llm = get_llm(a.provider, extract_model, key, a.temperature)
    tailor_llm = get_llm(a.provider, tailor_model, key, a.temperature)

    jd = None
    if a.jd:
        jd_file = Path(a.jd)
        if not jd_file.is_file():
            raise SystemExit(f"Job description file not found: {a.jd}")
        log.info("parsing job description")
        try:
            jd = parse_jd(extract_llm, load_text(jd_file), a.retries)  # .txt, .pdf or .docx
        except Exception as exc:  # e.g. wrong model name / bad key: short message, not a traceback
            raise SystemExit(f"Job description step failed: {exc}\n"
                             f"Check the model names (try --list-models) and your key.")

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = [f.stem for f in files]
    failed = 0
    for f in files:
        # Same stem with different extensions (a.pdf, a.txt) would overwrite each other.
        name = f.stem if stems.count(f.stem) == 1 else f"{f.stem}_{f.suffix[1:]}"
        try:
            for out in process_file(f, extract_llm, tailor_llm, jd, out_dir, name, a.retries, a.review):
                log.info("wrote %s", out)
        except Exception as exc:  # one bad file must not stop the batch
            failed += 1
            log.error("[FAILED] %s: %s", f.name, exc)
    log.info("done: %d ok, %d failed", len(files) - failed, failed)


if __name__ == "__main__":
    main()
