# ranker.py
import json
from pathlib import Path
from schemas import MatchResult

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
