# CS05 — Sports Commentator from Video: Implementation Guide

You write the code; this guide gives concepts, file layout, key snippets, and checkpoints.
Add docstrings/comments to every function (rule 8c).

---

## 0. Scope (confirmed decisions)

| Topic | Decision |
|-------|----------|
| Structure | Flat `Codebase/`, only `.py` + `execution.txt`, CLI only, no GUI |
| LLM 1 (vision) | Groq `qwen/qwen3.8-27b` — describe each key frame from the video |
| LLM 2 (text) | Groq `openai/gpt-oss-20b` — generate sports commentary from frame descriptions |
| Optional | TimeSformer (local torch) — action classification on frames (`--use-timesformer`) |
| Frame extraction | OpenCV: fixed interval (default 5s) + scene-change detection |
| TTS | Skipped (output is text with timestamps; mention TTS in report as future work) |
| Input | Video file (`.mp4`, `.avi`, `.mov`, `.mkv`) |
| Output | Commentary text with timeline printed to terminal + saved as `.txt` or `.json` |
| Env | pip + venv, Python 3.12+ |
| Keys | `GROQ_API_KEY` for both vision and text |

### How this satisfies rule 5 ("at least two LLMs")

| Model | Type | Role |
|-------|------|------|
| Groq `qwen/qwen3.8-27b` | Multimodal LLM | Analyses each key frame: players, actions, field position, score |
| Groq `openai/gpt-oss-20b` | Text LLM | Generates natural sports commentary from frame descriptions + timeline |
| TimeSformer (optional) | Video transformer | Classifies actions (goal, foul, pass, shot) — not an LLM, an enhancer |

Brief lists TimeSformer and Video Swin Transformer. We include TimeSformer as optional (`--use-timesformer`)
because it needs torch (~2-5GB) and runs slowly on CPU. The pipeline works without it. Report should
mention it as a used model (rule 8j).

---

## 1. Pipeline overview

```
video.mp4
    │
    ▼
frame_extractor (OpenCV)
    │  extract every N seconds + scene-change frames
    │  → [(timestamp, frame_image), ...]
    │
    ├──────────────────────────────────┐
    ▼                                  ▼ (optional)
frame_analyzer (Groq Qwen 27B)    action_classifier (TimeSformer)
    │  each frame → scene description    │  each frame → action label
    │  "Two players near the goal..."    │  "shot_on_goal", "foul"
    │                                    │
    └──────────────┬─────────────────────┘
                   ▼
         commentary_generator (Groq GPT-OSS 20B)
                   │  timeline + descriptions [+ action labels]
                   │  → "And it's a BRILLIANT shot! The striker..."
                   ▼
         output: commentary.txt / commentary.json
         (timestamp | commentary line)
```

---

## 2. File layout (flat, rule 8e)

```
Capstone_Project-CS05/
  README.md  requirements.txt  IMPLEMENTATION_GUIDE.md  .gitignore
  tests/                      # not submitted
  Codebase/
    main.py              # CLI entry
    config.py            # provider/model defaults, key resolution
    frame_extractor.py   # OpenCV: interval + scene-change frame extraction
    frame_analyzer.py    # Groq vision: frame → scene description
    action_classifier.py # TimeSformer: frame → action label (optional, needs torch)
    commentary_gen.py    # Groq text: descriptions + timeline → commentary
    output_writer.py     # format and write .txt / .json output
    execution.txt
  Report/
```

---

## 3. Phases (build in this order)

| Phase | Files | Checkpoint |
|-------|-------|-----------|
| 1 Setup | venv, install, Groq key | `python -c "import cv2; print('ok')"` |
| 2 Config | `config.py` | key resolution works |
| 3 Frame extraction | `frame_extractor.py` | Extracts frames from a test video, prints timestamps |
| 4 Frame analysis | `frame_analyzer.py` | Groq Qwen describes a frame |
| 5 Action classifier | `action_classifier.py` | TimeSformer labels a frame (optional) |
| 6 Commentary generation | `commentary_gen.py` | Text LLM generates commentary from descriptions |
| 7 Output writer | `output_writer.py` | Print timeline + save .txt/.json |
| 8 CLI | `main.py` | `execution.txt` commands work |
| 9 Tests + Report | `tests/`, `Report/` | pytest green, PDF ≤3 pages |

---

## Phase 1 — Setup

```bash
cd Capstone_Project-CS05
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: TimeSformer (adds ~2-5GB for torch)
pip install torch torchvision timm transformers
```

Verify:
```bash
python -c "import cv2; print('OpenCV', cv2.__version__)"
```

### Where to get sample sports videos
- **Kaggle:** search "soccer highlights", "cricket highlights", "NBA highlights"
- **YouTube:** download a short clip (30-60 seconds) with `yt-dlp`:
  ```bash
  pip install yt-dlp
  yt-dlp -f 'best[height<=720]' --max-filesize 50M -o './data/match.mp4' '<youtube-url>'
  ```
- **Pexels/Pixabay:** free stock sports videos (no copyright issues)
- Use short clips (30-120 seconds) for testing. Long videos = many API calls.
- Rule 6c: do NOT include videos in the submission zip.

---


## Phase 2 — Config

```python
# config.py
import os

PROVIDERS = ["groq", "ollama", "openai"]
DEFAULT_PROVIDER = "groq"

DEFAULT_MODELS = {
    "groq":   {"vision": "qwen/qwen3.8-27b",    "text": "openai/gpt-oss-20b"},
    "ollama": {"vision": "llava",                "text": "llama3.2:3b"},
    "openai": {"vision": "gpt-4o-mini",          "text": "gpt-4o-mini"},
}

KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}

# Frame extraction defaults
DEFAULT_INTERVAL = 5       # seconds between frames
SCENE_CHANGE_THRESHOLD = 30.0  # mean absolute difference threshold

# Supported video formats
SUPPORTED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def resolve_api_key(provider: str, cli_key: str | None) -> str | None:
    if provider == "ollama":
        return None
    key = cli_key or os.environ.get(KEY_ENV.get(provider, ""))
    if not key:
        raise SystemExit(f"Missing key: export {KEY_ENV.get(provider, 'API_KEY')}")
    return key
```

---

## Phase 3 — Frame extraction (OpenCV)

### Concept: Why not send the whole video to an LLM?

No current LLM API accepts video files directly. We must decompose the video into frames (images),
then analyse each frame individually. The challenge: a 60-second video at 30fps has 1800 frames.
Sending all of them to the vision API would be extremely slow and expensive.

**Solution:** extract only key frames:
1. **Interval sampling:** one frame every N seconds (captures the flow of play)
2. **Scene-change detection:** when consecutive frames differ significantly (captures sudden events
   like goals, fouls, celebrations — the moments that matter most for commentary)

### Concept: Scene-change detection with frame differencing

```
frame[t] ──► convert to grayscale ──► compute absolute difference with frame[t-1]
                                      ──► if mean(diff) > threshold ──► key frame!
```

This is a simple but effective heuristic. A sudden camera cut, a goal celebration, or a replay
produces a large frame difference. `cv2.absdiff` + `np.mean` is all you need.

```python
# frame_extractor.py
import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

def extract_frames(video_path: str, interval: float = 5.0,
                   scene_threshold: float = 30.0,
                   start: float = 0, end: float | None = None) -> list[tuple[float, np.ndarray]]:
    """Extract key frames from a video file.

    Returns a list of (timestamp_seconds, frame_bgr) tuples, sorted by time.
    Frames are selected by:
      1) Fixed interval (every `interval` seconds)
      2) Scene-change detection (mean absolute difference > scene_threshold)

    Args:
        video_path: path to the video file
        interval: seconds between interval-sampled frames
        scene_threshold: sensitivity for scene changes (lower = more frames)
        start: start time in seconds (skip earlier)
        end: end time in seconds (None = full video)
    """
    p = Path(video_path)
    if not p.is_file():
        raise SystemExit(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    end = min(end or duration, duration)
    log.info("Video: %.1fs, %.0f fps, %d frames. Extracting %.0f-%.0fs",
             duration, fps, total_frames, start, end)

    frames = []
    seen_times = set()
    prev_gray = None
    interval_frames = int(interval * fps)
    frame_idx = int(start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp = frame_idx / fps
        if timestamp > end:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        is_interval = (frame_idx % interval_frames == 0)
        is_scene_change = False

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            mean_diff = np.mean(diff)
            if mean_diff > scene_threshold:
                is_scene_change = True

        # Round timestamp to avoid near-duplicates
        t_rounded = round(timestamp, 1)
        if (is_interval or is_scene_change) and t_rounded not in seen_times:
            frames.append((timestamp, frame))
            seen_times.add(t_rounded)
            tag = "scene-change" if is_scene_change else "interval"
            log.debug("Frame at %.1fs (%s)", timestamp, tag)

        prev_gray = gray
        frame_idx += 1

    cap.release()
    frames.sort(key=lambda x: x[0])
    log.info("Extracted %d key frames", len(frames))
    return frames

def frame_to_jpeg_bytes(frame: np.ndarray) -> bytes:
    """Encode an OpenCV BGR frame to JPEG bytes (for sending to vision API)."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()

def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"
```

Checkpoint: extract frames from a 30-second video clip and print the timestamps.

---

## Phase 4 — Frame analysis (Groq vision)

Same pattern as CS04's `image_analyzer.py`, but with a sports-specific prompt.

```python
# frame_analyzer.py
import base64
import logging
from groq import Groq

log = logging.getLogger(__name__)

SPORTS_VISION_PROMPT = (
    "You are a sports video analyst. Describe what you see in this single frame from a sports video.\n"
    "Include:\n"
    "- Sport being played\n"
    "- Key action happening (shot, pass, tackle, celebration, etc.)\n"
    "- Player positions and movements\n"
    "- Score or scoreboard if visible\n"
    "- Any notable event (goal, foul, substitution, etc.)\n"
    "Be concise (2-3 sentences). Describe ONLY what is visible, do not invent details."
)

def analyze_frame(frame_bytes: bytes, api_key: str,
                  model: str = "qwen/qwen3.8-27b") -> str:
    """Send one frame (JPEG bytes) to Groq vision and return a scene description."""
    b64 = base64.b64encode(frame_bytes).decode("utf-8")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": SPORTS_VISION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        max_tokens=256,
    )
    return response.choices[0].message.content.strip()

def analyze_frames(frames: list, api_key: str, model: str) -> list[dict]:
    """Analyze all extracted frames. Returns [{"time": float, "time_str": str, "description": str}]."""
    from frame_extractor import frame_to_jpeg_bytes, format_timestamp
    results = []
    for i, (ts, frame) in enumerate(frames):
        log.info("Analyzing frame %d/%d (%.1fs)...", i+1, len(frames), ts)
        try:
            desc = analyze_frame(frame_to_jpeg_bytes(frame), api_key, model)
            results.append({"time": ts, "time_str": format_timestamp(ts), "description": desc})
        except Exception as e:
            log.warning("Frame at %.1fs failed: %s", ts, str(e)[:100])
            results.append({"time": ts, "time_str": format_timestamp(ts),
                            "description": f"[Frame analysis failed: {str(e)[:50]}]"})
    return results
```

Checkpoint: analyse one frame from your test video, print the description.

**Rate limiting:** Groq free tier limits requests per minute. For a 60-second video at 5-second
intervals, that's ~12 frames = ~12 API calls for vision + 1 for commentary = 13 total.
Longer videos or shorter intervals may hit rate limits. Add a small delay between calls if needed:
```python
import time; time.sleep(2)  # between frame analysis calls
```

---

## Phase 5 — Action classifier (TimeSformer, optional)

### Concept: What TimeSformer does

TimeSformer (Time-Space Transformer) is a video classification model. Given a short video clip
(a few seconds), it outputs a label from Kinetics-400 classes: "playing soccer", "shooting goal",
"tackling", "celebrating", "running", etc.

It does NOT describe the scene — it classifies the action. This is complementary to the vision
model's scene description.

```python
# action_classifier.py
import logging
import numpy as np

log = logging.getLogger(__name__)

_model = None
_processor = None

def _load_timesformer():
    """Lazy-load TimeSformer (only when --use-timesformer is passed)."""
    global _model, _processor
    if _model is not None:
        return
    log.info("Loading TimeSformer (this may take a moment on CPU)...")
    from transformers import AutoImageProcessor, TimesformerForVideoClassification
    model_name = "facebook/timesformer-base-finetuned-k400"
    _processor = AutoImageProcessor.from_pretrained(model_name)
    _model = TimesformerForVideoClassification.from_pretrained(model_name)
    log.info("TimeSformer loaded (%d classes)", _model.config.num_labels)

def classify_action(frames_window: list[np.ndarray]) -> str:
    """Classify the action in a window of frames (8 frames recommended).

    Args:
        frames_window: list of BGR numpy frames (OpenCV format). TimeSformer expects 8 frames.

    Returns:
        Predicted action label (e.g., "playing soccer", "shooting goal").
    """
    import torch
    _load_timesformer()
    # Convert BGR → RGB, resize to 224x224
    import cv2
    rgb_frames = [cv2.cvtColor(cv2.resize(f, (224, 224)), cv2.COLOR_BGR2RGB) for f in frames_window]
    # TimeSformer expects exactly 8 frames; pad or truncate
    while len(rgb_frames) < 8:
        rgb_frames.append(rgb_frames[-1])
    rgb_frames = rgb_frames[:8]
    inputs = _processor(images=rgb_frames, return_tensors="pt")
    with torch.no_grad():
        outputs = _model(**inputs)
    predicted_class = outputs.logits.argmax(-1).item()
    label = _model.config.id2label[predicted_class]
    return label
```

**Important notes:**
- TimeSformer on CPU is slow (~5-15 seconds per classification)
- It downloads ~350MB of weights on first run (from HuggingFace — may need to be downloaded from a non-corporate network)
- The Kinetics-400 labels are generic ("playing soccer") not event-specific ("goal scored")
- It enhances commentary but is not required for the pipeline to work

Checkpoint: `classify_action([frame]*8)` returns a label string.

---

## Phase 6 — Commentary generation (Groq text LLM)

### Concept: Turning frame descriptions into commentary

This is the creative step. The text LLM receives:
- A chronological list of frame descriptions with timestamps
- Optionally, action classification labels
- The sport name
- Instructions to generate exciting sports commentary

```python
# commentary_gen.py
import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

log = logging.getLogger(__name__)

COMMENTARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an enthusiastic professional {sport} commentator providing play-by-play commentary.\n"
     "You are given a sequence of frame descriptions from a sports video, each with a timestamp.\n"
     "Generate exciting, natural sports commentary for each moment.\n\n"
     "RULES:\n"
     "1) Each commentary line must start with the timestamp in [MM:SS] format.\n"
     "2) Match the energy to the action: calm for build-up, excited for shots/goals/fouls.\n"
     "3) Use ONLY what the frame descriptions tell you. Do NOT invent player names, scores or\n"
     "   events not described. If you cannot identify players, use positional descriptions\n"
     "   ('the striker', 'the defender', 'the goalkeeper').\n"
     "4) Bridge gaps between frames with transitional commentary.\n"
     "5) If an action label is provided, incorporate it naturally.\n"
     "6) Keep each line 1-3 sentences.\n"
     "7) End with a brief summary of the segment."),
    ("human", "SPORT: {sport}\n\nFRAME DESCRIPTIONS:\n{frame_data}"),
])

def generate_commentary(llm, frame_results: list[dict], sport: str = "sports",
                        action_labels: dict | None = None) -> str:
    """Generate commentary text from analysed frame descriptions.

    Args:
        llm: LangChain text LLM
        frame_results: [{"time": float, "time_str": str, "description": str}]
        sport: sport name for commentary style
        action_labels: optional {time_str: action_label} from TimeSformer
    """
    lines = []
    for f in frame_results:
        line = f"[{f['time_str']}] {f['description']}"
        if action_labels and f["time_str"] in action_labels:
            line += f" (Action: {action_labels[f['time_str']]})"
        lines.append(line)
    frame_data = "\n".join(lines)
    log.info("Generating commentary for %d frames...", len(frame_results))
    chain = COMMENTARY_PROMPT | llm | StrOutputParser()
    return chain.invoke({"sport": sport, "frame_data": frame_data}).strip()
```

Checkpoint: pass 3-4 fake frame descriptions, verify commentary has timestamps and excitement.

---

## Phase 7 — Output writer

```python
# output_writer.py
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
```

---

## Phase 8 — `main.py` (CLI)

```python
# main.py — pseudocode
import argparse, logging
from config import DEFAULT_MODELS, DEFAULT_PROVIDER, PROVIDERS, resolve_api_key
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
    if a.list_models: ...; return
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
```

Checkpoint: every command in `execution.txt` runs and produces output.

---

## Advanced concepts

### A. Frame differencing for scene-change detection
```
|diff| = |frame[t] - frame[t-1]|   (per pixel, grayscale)
mean(|diff|) > threshold  →  scene change
```
Typical threshold: 25-40. Lower = more sensitive (more frames). Tune with your test video.

### B. Rate limiting strategy
Groq free tier: ~30 requests/min. For a 60s video at 5s intervals:
- 12 frames × 1 vision call = 12 calls
- 1 commentary call = 1 call
- Total: 13 calls → fits in 1 minute

For longer videos, add `time.sleep(2)` between frame analysis calls or increase `--interval`.

### C. TimeSformer Kinetics-400 labels relevant to sports
`playing soccer`, `playing basketball`, `playing cricket`, `kicking soccer ball`,
`shooting goal`, `dribbling basketball`, `tackling`, `celebrating`, `stretching`,
`juggling soccer ball`, `heading soccer ball`

---

## Final checklist
- [ ] `Codebase/` has only `.py` + `execution.txt`; no videos, output, `__pycache__/`, keys
- [ ] Docstring/comment on every function
- [ ] `python main.py ...` works from `Codebase/`
- [ ] Two distinct LLMs (Groq vision + Groq text)
- [ ] Output has timestamps (`[MM:SS]` format) as required by instruction 9e
- [ ] Folder named `Capstone_Project-CS05`

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS05"
rsync -a --exclude data --exclude output --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS05/Codebase Capstone_Project-CS05/Report "$STAGE/Capstone_Project-CS05/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS05.zip Capstone_Project-CS05)
unzip -l ~/Desktop/Capstone_Project-CS05.zip
```
