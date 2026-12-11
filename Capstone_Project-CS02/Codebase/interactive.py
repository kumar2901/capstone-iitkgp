"""Interactive refinement loop: filter, adjust JD, re-rank candidates."""
import logging

from ranker import print_detail, print_table, rank, write_json
from scorer import score_candidate

log = logging.getLogger(__name__)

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


def _rescore_all(jd, extract_llm, score_llm, cv_texts, retries, llm_weight):
    """Re-score every candidate against updated JD requirements."""
    results = []
    for fname, text in cv_texts.items():
        try:
            results.append(score_candidate(extract_llm, score_llm, text, jd,
                                           fname, retries, llm_weight))
        except Exception as exc:
            log.error("[FAILED] %s: %s", fname, exc)
    return rank(results)


def interactive_loop(ranked, jd, extract_llm, score_llm, cv_texts,
                     out_dir, retries, llm_weight=0.7):
    """Run the interactive refinement prompt."""
    full = ranked[:]
    filtered = ranked[:]
    print(HELP)
    while True:
        try:
            cmd = input("sort> ").strip()
        except EOFError:
            return
        if not cmd:
            continue
        if cmd == "done":
            return
        if cmd == "rank":
            print_table(filtered)
        elif cmd.startswith("detail "):
            try:
                idx = int(cmd.split()[1]) - 1
                if 0 <= idx < len(filtered):
                    print_detail(filtered[idx])
                else:
                    print(f"Invalid rank. Use 1-{len(filtered)}")
            except ValueError:
                print("Usage: detail <rank-number>")
        elif cmd.startswith("filter skill "):
            skill = cmd.split(maxsplit=2)[2].lower()
            filtered = [r for r in full
                        if skill in r.candidate_name.lower()
                        or any(skill in s.evidence.lower() for s in r.requirement_scores)
                        or any(skill in s.requirement.lower() for s in r.requirement_scores
                               if s.score >= 5)]
            if not filtered:
                print(f"No candidates match skill '{skill}'. Use 'reset' to clear filters.")
            else:
                print_table(filtered)
        elif cmd.startswith("filter score "):
            try:
                min_s = float(cmd.split()[2])
                filtered = [r for r in full if r.final_score >= min_s]
                if not filtered:
                    print(f"No candidates with score >= {min_s}. Use 'reset'.")
                else:
                    print_table(filtered)
            except ValueError:
                print("Usage: filter score <number>")
        elif cmd == "reset":
            filtered = full[:]
            print_table(filtered)
        elif cmd.startswith("adjust "):
            parts = cmd.split(maxsplit=2)
            if len(parts) < 3:
                print("Usage: adjust <requirement-index> <new text>")
                continue
            try:
                idx = int(parts[1]) - 1
                if 0 <= idx < len(jd.requirements):
                    old = jd.requirements[idx]
                    jd.requirements[idx] = parts[2]
                    print(f"Changed requirement {idx+1}: '{old}' → '{parts[2]}'")
                    confirm = input(f"Re-score {len(cv_texts)} candidates? (y/n) ").strip().lower()
                    if confirm == "y":
                        full = _rescore_all(jd, extract_llm, score_llm, cv_texts, retries, llm_weight)
                        filtered = full[:]
                        print_table(filtered)
                    else:
                        jd.requirements[idx] = old
                        print("Reverted.")
                else:
                    print(f"Index out of range. Requirements: 1-{len(jd.requirements)}")
            except ValueError:
                print("Usage: adjust <requirement-index> <new text>")
        elif cmd.startswith("add "):
            new_req = cmd.split(maxsplit=1)[1]
            jd.requirements.append(new_req)
            print(f"Added requirement {len(jd.requirements)}: '{new_req}'")
            confirm = input(f"Re-score {len(cv_texts)} candidates? (y/n) ").strip().lower()
            if confirm == "y":
                full = _rescore_all(jd, extract_llm, score_llm, cv_texts, retries, llm_weight)
                filtered = full[:]
                print_table(filtered)
            else:
                jd.requirements.pop()
                print("Reverted.")
        elif cmd.startswith("remove "):
            try:
                idx = int(cmd.split()[1]) - 1
                if 0 <= idx < len(jd.requirements):
                    removed = jd.requirements.pop(idx)
                    print(f"Removed requirement {idx+1}: '{removed}'")
                    confirm = input(f"Re-score {len(cv_texts)} candidates? (y/n) ").strip().lower()
                    if confirm == "y":
                        full = _rescore_all(jd, extract_llm, score_llm, cv_texts, retries, llm_weight)
                        filtered = full[:]
                        print_table(filtered)
                    else:
                        jd.requirements.insert(idx, removed)
                        print("Reverted.")
                else:
                    print(f"Index out of range. Requirements: 1-{len(jd.requirements)}")
            except ValueError:
                print("Usage: remove <requirement-index>")
        elif cmd == "export":
            path = f"{out_dir}/results.json"
            write_json(filtered, path)
            print(f"Exported to {path}")
        else:
            print(HELP)
