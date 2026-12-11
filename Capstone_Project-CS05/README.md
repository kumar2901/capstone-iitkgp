# CS05 — Sports Commentator from Video

Terminal tool that generates play-by-play sports commentary from a video file. Extracts key frames,
analyses each with a vision LLM, then generates exciting commentary with timestamps. No GUI.

Pipeline: `video → OpenCV (extract frames) → Groq Qwen 27B (describe frames) → Groq GPT-OSS 20B (generate commentary) → text output`

- **Model 1 (vision):** Groq `qwen/qwen3.8-27b` — describes each key frame
- **Model 2 (text):** Groq `openai/gpt-oss-20b` — generates sports commentary from descriptions
- **Optional:** TimeSformer (local torch) — action classification (`--use-timesformer`)

Build steps: see `IMPLEMENTATION_GUIDE.md`.

---

## 1. One-time setup
```bash
cd Capstone_Project-CS05
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: TimeSformer action classification (adds ~2-5GB for torch)
pip install torch torchvision timm transformers
```

## 2. API key
```bash
export GROQ_API_KEY='<your key>'    # used for both vision and text models
```

## 3. Prepare input
Put a short sports video clip (30-120 seconds, `.mp4`) in `Codebase/data/`:
```bash
mkdir -p data
# Download from: Pexels, Pixabay (free), Kaggle (sports highlights), or yt-dlp
```
Rule 6c: do NOT include videos in the submission zip.

---

## 4. Run

### Basic
```bash
python main.py --video ./data/match.mp4 --output ./output
```

### Specify the sport
```bash
python main.py --video ./data/match.mp4 --sport football
```

### Adjust frame interval
```bash
python main.py --video ./data/match.mp4 --interval 3    # every 3 seconds (more frames, more API calls)
```

### Process only a segment
```bash
python main.py --video ./data/match.mp4 --start 30 --end 120
```

### With TimeSformer action classification
```bash
python main.py --video ./data/match.mp4 --use-timesformer
```

### JSON output (with per-frame descriptions)
```bash
python main.py --video ./data/match.mp4 --format json --output ./output
```

---

## 5. Command-line options

| Option | Meaning |
|--------|---------|
| `--video PATH` | Sports video file (required) |
| `--sport NAME` | Sport name for commentary style (default: "sports") |
| `--interval N` | Seconds between sampled frames (default: 5) |
| `--output DIR` | Output folder (default: `./output`) |
| `--format FMT` | `txt` (default) or `json` |
| `--start N` | Start time in seconds (default: 0) |
| `--end N` | End time in seconds (default: full video) |
| `--provider NAME` | `groq` (default), `ollama`, `openai` |
| `--vision-model ID` | Override vision model |
| `--text-model ID` | Override text model |
| `--api-key KEY` | API key |
| `--use-timesformer` | Enable TimeSformer action classification (needs torch) |
| `--list-models` | Print available Groq models |

---

## 6. How it works

### Step 1: Frame extraction (OpenCV)
Frames are extracted at two triggers:
- **Fixed interval:** every N seconds (default 5)
- **Scene change:** when consecutive frames differ significantly (catches goals, fouls, celebrations)

### Step 2: Frame analysis (Groq Qwen 27B)
Each key frame is sent to the vision model with a sports-focused prompt. It describes: sport, action, player positions, scoreboard (if visible).

### Step 3: Commentary generation (Groq GPT-OSS 20B)
All frame descriptions with timestamps are sent to the text LLM. It generates natural, excited commentary with `[MM:SS]` timestamps bridging gaps between frames.

### Step 4 (optional): TimeSformer
Classifies the action in each frame window (e.g., "playing soccer", "kicking soccer ball"). Labels are added to the commentary prompt to improve accuracy.

### Output example
```
============================================================
  SPORTS COMMENTARY
============================================================
[00:00] And we're underway! The teams are lined up on the pitch...
[00:05] Quick passing in midfield, the home side looking to build...
[00:10] OH! A sudden burst of pace from the striker on the right wing!
[00:12] WHAT A SHOT! The ball rockets toward the top corner!
[00:15] The goalkeeper stretches... but it's IN! GOAL!

Summary: An exciting opening to the match with early pressure...
============================================================
```

---

## 7. Troubleshooting

| Message | Fix |
|---------|-----|
| `Missing key: export GROQ_API_KEY` | set the key |
| `Cannot open video` | check path and format (`.mp4`, `.avi`, `.mov`) |
| `429` / rate limit | increase `--interval` or add `time.sleep(2)` between calls |
| TimeSformer slow | expected on CPU (~10s per frame); use `--interval 10` to reduce frames |
| `No module named torch` | TimeSformer needs `pip install torch torchvision timm transformers` |
| Poor commentary | try `--sport football` (or the actual sport); increase `--interval` to 3 for more frames |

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
- Commentary output has `[MM:SS]` timestamps (instruction 9e)
- Two distinct LLMs + optional TimeSformer
