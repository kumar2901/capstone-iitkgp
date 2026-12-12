"""CS05 - Sports Commentator from Video. Entry point: parses CLI args and runs the pipeline.

Pipeline: video -> key frames (OpenCV) -> frame descriptions (vision LLM) -> [MM:SS.s] timeline commentary (text LLM)
"""
import argparse
import logging
from pathlib import Path
from config import (DEFAULT_INTERVAL, DEFAULT_MODELS, DEFAULT_PROVIDER, MAX_FRAMES,
                    PROVIDERS, SCENE_CHANGE_THRESHOLD, resolve_api_key)
from llm_provider import list_models
from frame_extractor import extract_frames
from frame_analyzer import analyze_frames
from commentary_gen import generate_commentary
from output_writer import print_commentary, save_txt, save_json

log = logging.getLogger("sports_commentator")

def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    ap = argparse.ArgumentParser(description="Sports Commentator from Video")
    ap.add_argument("--video", help="path to sports video file")
    ap.add_argument("--sport", default="sports", help="sport name (football, cricket, basketball...)")
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                    help=f"seconds between interval-sampled frames (default {DEFAULT_INTERVAL})")
    ap.add_argument("--scene-threshold", type=float, default=SCENE_CHANGE_THRESHOLD,
                    help=f"scene-change sensitivity, mean grey-level diff 0-255; lower = more frames "
                         f"(default {SCENE_CHANGE_THRESHOLD})")
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES,
                    help=f"maximum key frames sent to the vision model (default {MAX_FRAMES})")
    ap.add_argument("--output", default="./output")
    ap.add_argument("--format", choices=["txt", "json"], default="txt")
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS,
                    help=f"LLM provider for vision + text (default: {DEFAULT_PROVIDER})")
    ap.add_argument("--vision-model", help="override vision model")
    ap.add_argument("--text-model", help="override text model")
    ap.add_argument("--api-key", help="API key (or set GROQ_API_KEY / OPENAI_API_KEY)")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--use-timesformer", action="store_true", help="enable action classification (needs torch)")
    ap.add_argument("--list-models", action="store_true")
    return ap.parse_args()

def main() -> None:
    """Extract frames, describe them, generate commentary and save it."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models:
        print("\n".join(list_models(a.provider, key)))
        return
    if not a.video:
        raise SystemExit("--video is required")
    models = DEFAULT_MODELS[a.provider]

    # 1. Extract key frames
    if a.interval <= 0 or a.max_frames < 1:
        raise SystemExit("--interval must be > 0 and --max-frames >= 1")
    frames = extract_frames(a.video, a.interval, a.scene_threshold, start=a.start, end=a.end,
                            max_frames=a.max_frames)

    # 2. Analyse frames with vision model
    frame_results = analyze_frames(frames, a.provider, a.vision_model or models["vision"], key)

    # 3. Optional: action classification
    action_labels = None
    if a.use_timesformer:
        from action_classifier import classify_action
        from frame_extractor import extract_clip, format_timestamp
        action_labels = {}
        for ts, _ in frames:
            # 8 real consecutive frames around the key frame (TimeSformer needs motion)
            clip = extract_clip(a.video, ts, num_frames=8, span=2.0)
            if clip:
                action_labels[format_timestamp(ts)] = classify_action(clip)

    # 4. Generate commentary
    from llm_provider import get_llm
    text_llm = get_llm(a.provider, a.text_model or models["text"], key)
    commentary = generate_commentary(text_llm, frame_results, a.sport, action_labels)

    # 5. Output
    print_commentary(commentary)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    stem = f"{a.output}/commentary_{Path(a.video).stem}"   # one file per video, runs on other videos are kept
    if a.format == "json":
        save_json(frame_results, commentary, a.video, f"{stem}.json")
    else:
        save_txt(commentary, f"{stem}.txt")

if __name__ == "__main__":
    main()
