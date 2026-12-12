"""Output: print commentary to the terminal and save it as .txt or .json."""
import json
from pathlib import Path

def print_commentary(commentary: str) -> None:
    """Print commentary to terminal with formatting."""
    print("\n" + "=" * 60)
    print("  SPORTS COMMENTARY")
    print("=" * 60)
    print(commentary)
    print("=" * 60 + "\n")

def save_txt(commentary: str, path: str) -> None:
    """Save commentary as plain text."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(commentary, encoding="utf-8")

def save_json(frame_results: list[dict], commentary: str, video_path: str, path: str) -> None:
    """Save full results as JSON with per-frame data and commentary."""
    data = {
        "video": video_path,
        "frames_analyzed": len(frame_results),
        "frame_descriptions": frame_results,
        "commentary": commentary,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
