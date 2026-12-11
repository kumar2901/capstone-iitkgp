import argparse, logging
from pathlib import Path
from config import DEFAULT_MODELS, DEFAULT_PROVIDER, PROVIDERS, resolve_api_key
from llm_provider import list_models
from frame_extractor import extract_frames
from frame_analyzer import analyze_frames
from commentary_gen import generate_commentary
from output_writer import print_commentary, save_txt, save_json

log = logging.getLogger("sports_commentator")

def parse_args():
    ap = argparse.ArgumentParser(description="Sports Commentator from Video")
    ap.add_argument("--video", help="path to sports video file")
    ap.add_argument("--sport", default="sports", help="sport name (football, cricket, basketball...)")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between sampled frames")
    ap.add_argument("--output", default="./output")
    ap.add_argument("--format", choices=["txt", "json"], default="txt")
    ap.add_argument("--provider", default=DEFAULT_PROVIDER, choices=PROVIDERS)
    ap.add_argument("--vision-model", help="override vision model")
    ap.add_argument("--text-model", help="override text model")
    ap.add_argument("--api-key")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--use-timesformer", action="store_true", help="enable action classification (needs torch)")
    ap.add_argument("--list-models", action="store_true")
    return ap.parse_args()

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse_args()
    key = resolve_api_key(a.provider, a.api_key)
    if a.list_models:
        print("\n".join(list_models(a.provider, key)))
        return
    if not a.video: raise SystemExit("--video is required")
    models = DEFAULT_MODELS[a.provider]

    # 1. Extract key frames
    frames = extract_frames(a.video, a.interval, start=a.start, end=a.end)

    # 2. Analyse frames with vision model
    frame_results = analyze_frames(frames, key, a.vision_model or models["vision"])

    # 3. Optional: action classification
    action_labels = None
    if a.use_timesformer:
        from action_classifier import classify_action
        from frame_extractor import format_timestamp
        action_labels = {}
        for ts, frame in frames:
            label = classify_action([frame] * 8)
            action_labels[format_timestamp(ts)] = label

    # 4. Generate commentary
    from llm_provider import get_llm
    text_llm = get_llm(a.provider, a.text_model or models["text"], key)
    commentary = generate_commentary(text_llm, frame_results, a.sport, action_labels)

    # 5. Output
    print_commentary(commentary)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    if a.format == "json":
        save_json(frame_results, commentary, a.video, f"{a.output}/commentary.json")
    else:
        save_txt(commentary, f"{a.output}/commentary.txt")

if __name__ == "__main__":
    main()
