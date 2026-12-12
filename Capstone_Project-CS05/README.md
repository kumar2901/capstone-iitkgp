# CS05 — Sports Commentator from Video

Terminal tool that generates play-by-play sports commentary from a video file. Extracts key frames,
analyses each with a vision LLM, then generates exciting commentary with timestamps. No GUI.

Pipeline: `video → OpenCV (extract frames) → vision LLM (describe frames) → text LLM (generate commentary) → text output`

- **Model 1 (vision):** describes each key frame
- **Model 2 (text):** generates sports commentary from the descriptions
- **Providers:** **Ollama is the default** (local, no API key). `--provider groq` / `--provider openai` switch BOTH the
  vision and the text LLM to that API (key from the environment variable or `--api-key`).
- **Optional:** TimeSformer (local torch) — action classification (`--use-timesformer`)

| `--provider` | Vision LLM (frames) | Text LLM (commentary) | Key |
|--------------|---------------------|-----------------------|-----|
| `ollama` (default) | `llava` | `llama3.2:3b` | none |
| `groq` | `qwen/qwen3.8-27b` | `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| `openai` | `gpt-4o` | `gpt-4o-mini` | `OPENAI_API_KEY` |

Build steps: see `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup
```bash
cd Capstone_Project-CS05
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Default provider: Ollama (local, no key)
brew install ollama          # or https://ollama.com/download
ollama serve                 # keep running
ollama pull llava            # vision LLM
ollama pull llama3.2:3b      # text LLM

# Optional: TimeSformer action classification (adds ~2-5GB for torch)
pip install torch torchvision transformers
```

## 2. API key (only for hosted providers)
```bash
export GROQ_API_KEY="<your-key>"      # --provider groq (vision + text)
export OPENAI_API_KEY="<your-key>"    # --provider openai (vision + text)
```
Or pass `--api-key <your-key>`. The default Ollama provider needs no key.

## 3. Prepare input
Video clips (any format OpenCV can open, e.g. `.mp4`, `.avi`, `.mov`) go in `Codebase/data/`:
```
Codebase/
  data/     tackles_60s.mp4, scoring_94.avi, tackle_8.avi   <- sample clips, local only
  output/                                                   <- commentary_<video-stem>.txt / .json
```
Samples: `tackles_60s.mp4` (60 s tackle highlights reel), `scoring_94.avi` (1.6 s), `tackle_8.avi` (0.5 s).
Output is written to `output/commentary_<video-stem>.txt` (or `.json`), so runs on other videos are kept.
More clips: Pexels, Pixabay (free), Kaggle (sports highlights).
Rule 6c: do NOT include videos in the submission zip.

---

## 4. Run (same as `Codebase/execution.txt`, from `Codebase/`)

### 1) 60-second tackle highlights reel (12 camera cuts -> timeline) (default: Ollama llava + llama3.2:3b)
```bash
python main.py --video ./data/tackles_60s.mp4 --sport football --output ./output
```

### 2)–5) Hosted providers (vision + text follow `--provider`)
```bash
# 2) Groq (vision: qwen/qwen3.8-27b, text: openai/gpt-oss-20b)
export GROQ_API_KEY="<your-key>"
python main.py --video ./data/tackles_60s.mp4 --sport football --output ./output --provider groq

# 3) Short scoring clip (1.6 s): too short for interval sampling, so 4 evenly spaced frames are used
python main.py --video ./data/scoring_94.avi --sport football --output ./output --provider groq

# 4) Short tackle clip (0.5 s)
python main.py --video ./data/tackle_8.avi --sport football --output ./output --provider groq

# 5) OpenAI (vision: gpt-4o, text: gpt-4o-mini)
export OPENAI_API_KEY="<your-key>"
python main.py --video ./data/tackles_60s.mp4 --sport football --output ./output --provider openai
```

### 6) Denser sampling: frame every 2 s, more sensitive cut detection, up to 30 frames
```bash
python main.py --video ./data/tackles_60s.mp4 --sport football --interval 2 --scene-threshold 12 --max-frames 30 --output ./output --provider groq
```

### 7) Process only a segment (start/end in seconds)
```bash
python main.py --video ./data/tackles_60s.mp4 --sport football --start 20 --end 35 --output ./output --provider groq
```

### 8) Override models
```bash
python main.py --video ./data/tackles_60s.mp4 --provider groq --vision-model qwen/qwen3.8-27b --text-model openai/gpt-oss-120b --output ./output
```

### 9) Save commentary as JSON (with per-frame descriptions)
```bash
python main.py --video ./data/tackles_60s.mp4 --sport football --output ./output --format json --provider groq
```

### 10) Optional TimeSformer action classification (8 consecutive frames around each key frame)
```bash
python main.py --video ./data/scoring_94.avi --sport football --use-timesformer --output ./output --provider groq
```

### 11) List available models (groq/openai)
```bash
python main.py --list-models --provider groq
```

---

## 5. Command-line options

| Option | Meaning |
|--------|---------|
| `--video PATH` | Sports video file (required) |
| `--sport NAME` | Sport name for commentary style (default: "sports") |
| `--interval N` | Seconds between interval-sampled frames (default: 5.0) |
| `--scene-threshold X` | Scene-change sensitivity: mean grey-level difference 0–255; lower = more frames (default: 20.0) |
| `--max-frames N` | Maximum key frames sent to the vision model (default: 20) |
| `--output DIR` | Output folder (default: `./output`) |
| `--format FMT` | `txt` (default) or `json` |
| `--start N` | Start time in seconds (default: 0) |
| `--end N` | End time in seconds (default: full video) |
| `--provider NAME` | `ollama` (default), `groq`, `openai`; sets both the vision and the text LLM |
| `--vision-model ID` | Override vision model |
| `--text-model ID` | Override text model |
| `--api-key KEY` | API key (or set `GROQ_API_KEY` / `OPENAI_API_KEY`) |
| `--use-timesformer` | Enable TimeSformer action classification (needs torch) |
| `--list-models` | Print available models for `--provider groq` / `openai` (for Ollama use `ollama list`) |

---

## 6. How it works

### Step 1: Frame extraction (OpenCV)
Key frames are selected by:
- **Fixed interval:** one frame every `--interval` seconds (default 5.0)
- **Camera cut:** one frame per cut, when the mean grey-level difference between consecutive frames exceeds
  `--scene-threshold` (default 20.0), at most one per 1 s (catches goals, fouls, celebrations)
- **Short clips:** clips too short for that get 4 evenly spaced frames
- **Cap:** at most `--max-frames` (default 20), keeping camera cuts first

### Step 2: Frame analysis (vision LLM: llava / qwen/qwen3.8-27b / gpt-4o)
Each key frame is sent to the vision model with a sports-focused prompt. It describes: sport, action, player positions, scoreboard (if visible).
Vision calls are retried with back-off on API errors (e.g. rate limits), and `<think>` blocks from reasoning models are stripped.

### Step 3: Commentary generation (text LLM: llama3.2:3b / openai/gpt-oss-20b / gpt-4o-mini)
All frame descriptions with timestamps are sent to the text LLM. It generates natural, excited commentary with `[MM:SS.s]` timestamps (e.g. `[00:08.1]`) bridging gaps between frames.

### Step 4 (optional): TimeSformer
Classifies the action around each key frame from 8 consecutive frames over a 2 s window (e.g., "playing soccer", "kicking soccer ball"). Labels are added to the commentary prompt to improve accuracy.

### Output example
```
============================================================
  SPORTS COMMENTARY
============================================================
[00:00.0] And we're underway! The teams are lined up on the pitch...
[00:05.0] Quick passing in midfield, the home side looking to build...
[00:08.1] OH! A sudden burst of pace from the striker on the right wing!
[00:12.4] WHAT A SHOT! The ball rockets toward the top corner!
[00:15.0] The goalkeeper stretches... but it's IN! GOAL!

Summary: An exciting opening to the match with early pressure...
============================================================
```

---

## 7. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing key: pass --api-key or export GROQ_API_KEY` | only for `--provider groq`; set the key |
| `Connection refused` / `model not found` (Ollama) | start `ollama serve`; `ollama pull llava` and `ollama pull llama3.2:3b` |
| `Video not found` / `Cannot open video` | check the path (run from `Codebase/`) and that OpenCV can read the format (`.mp4`, `.avi`, `.mov`) |
| `429` / rate limit (Groq) | vision calls are retried automatically; otherwise increase `--interval` or lower `--max-frames` (fewer frames = fewer API calls) and re-run |
| TimeSformer slow | expected on CPU (~10s per frame); use `--interval 10` to reduce frames |
| `No module named torch` | TimeSformer needs `pip install torch torchvision transformers` |
| Poor commentary | try `--sport football` (or the actual sport); lower `--interval` to 3 or `--scene-threshold` for more frames |

---

## 8. Submission

```bash
cd "/Users/r0s0f08/Downloads/Capstone Projects"
STAGE=$(mktemp -d) && mkdir "$STAGE/Capstone_Project-CS05"
rsync -a --exclude data --exclude output --exclude __pycache__ --exclude .DS_Store \
  Capstone_Project-CS05/Codebase Capstone_Project-CS05/Report "$STAGE/Capstone_Project-CS05/"
(cd "$STAGE" && zip -r ~/Desktop/Capstone_Project-CS05.zip Capstone_Project-CS05)
unzip -l ~/Desktop/Capstone_Project-CS05.zip
```

Checklist:
- Folder name `Capstone_Project-CS05`
- `Codebase/`: `main.py`, other `.py` files, `execution.txt` only; no videos, output, keys
- `Report/`: final PDF (≤3 pages, font ≥12)
- Commentary output has `[MM:SS.s]` timestamps (instruction 9e)
- Two distinct LLMs + optional TimeSformer
