"""CS02 - CV Sorting using LLMs. Entry point: parses CLI args and runs the pipeline.

Pipeline: load CVs → extract each (LLM 1) → parse JD (LLM 1) → score each (LLM 2) + keyword → rank → output
"""
import argparse
import logging
from pathlib import Path

from config import DEFAULT_MODELS, DEFAULT_PROVIDER, EXTRACT_REASONING_EFFORT, PROVIDERS, resolve_api_key
from document_loader import list_inputs, load_text
from jd_parser import parse_jd
from llm_provider import get_llm, list_models
from ranker import print_table, rank, write_json
from scorer import score_candidate

log = logging.getLogger("cv_sort")


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    ap = argparse.ArgumentParser(description="CV sorting using LLMs")
    ap.add_argument("--cvs", help="file or folder of CVs (.txt/.pdf/.docx)")
    ap.add_argument("--jd", help="job description file (.txt/.pdf/.docx)")
    ap.add_argument("--output", default="./output", help="output folder (default ./output)")
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS)
    ap.add_argument("--extract-model", help="model for extraction / JD parsing (Gemma stage)")
    ap.add_argument("--score-model", help="model for scoring / explaining (Llama stage)")
    ap.add_argument("--api-key", help="API key; or set the provider's environment variable")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="sampling temperature (default 0 = most repeatable scores)")
    ap.add_argument("--retries", type=int, default=3, help="LLM retries on invalid JSON")
    ap.add_argument("--interactive", action="store_true", help="interactive refinement loop")
    ap.add_argument("--top", type=int, help="show only top N candidates")
    ap.add_argument("--min-score", type=float, default=0.0, help="hide candidates below this score")
    ap.add_argument("--list-models", action="store_true",
                    help="print the model IDs your key can use (groq/openai) and exit")
    ap.add_argument("--llm-weight", type=float, default=0.7,
                    help="weight for LLM score vs keyword (0.0-1.0, default 0.7)")
    return ap.parse_args()


def main() -> None:
    """Resolve models, parse JD, score every CV, rank and output."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)

    # --list-models: print and exit
    if a.list_models:
        print("\n".join(list_models(a.provider, key)))
        return

    # Validate required args
    if not 0.0 <= a.llm_weight <= 1.0:
        raise SystemExit("--llm-weight must be between 0.0 and 1.0")
    if not a.cvs:
        raise SystemExit("--cvs is required (unless --list-models is used)")
    if not a.jd:
        raise SystemExit("--jd is required")

    # Build LLMs
    models = DEFAULT_MODELS[a.provider]
    extract_model = a.extract_model or models["extract"]
    score_model = a.score_model or models["score"]
    log.info("provider=%s extract=%s score=%s", a.provider, extract_model, score_model)
    # Extraction needs little reasoning (see config.EXTRACT_REASONING_EFFORT); scoring keeps the default.
    extract_llm = get_llm(a.provider, extract_model, key, a.temperature, EXTRACT_REASONING_EFFORT)
    score_llm = get_llm(a.provider, score_model, key, a.temperature)

    # Parse JD once
    jd_file = Path(a.jd)
    if not jd_file.is_file():
        raise SystemExit(f"Job description file not found: {a.jd}")
    try:
        jd = parse_jd(extract_llm, load_text(jd_file), a.retries)
    except Exception as exc:
        raise SystemExit(f"Job description step failed: {exc}\n"
                         f"Check the model names (try --list-models) and your key.")
    log.info("JD parsed: %d requirements, %d keywords", len(jd.requirements), len(jd.keywords))

    # Score each CV
    files = list_inputs(a.cvs)
    results = []
    failed = 0
    for f in files:
        log.info("Scoring %s ...", f.name)
        try:
            result = score_candidate(extract_llm, score_llm, load_text(f), jd,
                                     f.name, a.retries, a.llm_weight)
            results.append(result)
        except Exception as exc:
            failed += 1
            log.error("[FAILED] %s: %s", f.name, exc)

    # Rank, filter, output
    ranked = rank(results)
    if a.min_score > 0:
        ranked = [r for r in ranked if r.final_score >= a.min_score]
    if a.top:
        ranked = ranked[:a.top]
    print_table(ranked)
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(ranked, str(out_dir / "results.json"))
    log.info("done: %d scored, %d failed, results in %s", len(results), failed, out_dir / "results.json")

    # Interactive loop
    if a.interactive:
        from interactive import interactive_loop
        # Build cv_texts dict: {filename: text} for re-scoring after JD changes
        cv_texts = {}
        for f in files:
            try:
                cv_texts[f.name] = load_text(f)
            except Exception:
                pass
        interactive_loop(ranked, jd, extract_llm, score_llm, cv_texts,
                         str(out_dir), a.retries, a.llm_weight)


if __name__ == "__main__":
    main()
