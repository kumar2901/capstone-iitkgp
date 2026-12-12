"""Key-frame extraction with OpenCV: fixed-interval sampling plus scene-change detection."""
import logging
from pathlib import Path

import cv2
import numpy as np

from config import (DEFAULT_INTERVAL, MAX_FRAMES, MIN_FRAMES, MIN_SCENE_GAP,
                    SCENE_CHANGE_THRESHOLD, SUPPORTED_VIDEO)

log = logging.getLogger(__name__)

def _even_subset(items: list, k: int) -> list:
    """Pick k items spread evenly over the list (keeps the first and last)."""
    if len(items) <= k:
        return items
    if k <= 1:
        return items[:k]
    step = (len(items) - 1) / (k - 1)
    return [items[round(i * step)] for i in range(k)]


def extract_frames(video_path: str, interval: float = DEFAULT_INTERVAL,
                   scene_threshold: float = SCENE_CHANGE_THRESHOLD,
                   start: float = 0, end: float | None = None,
                   min_frames: int = MIN_FRAMES, max_frames: int = MAX_FRAMES
                   ) -> list[tuple[float, np.ndarray]]:
    """Extract key frames from a video file.

    Returns a list of (timestamp_seconds, frame_bgr) tuples, sorted by time.
    Frames are selected by:
      1) Fixed interval (every `interval` seconds)
      2) Scene-change detection: mean absolute grey-level difference between consecutive
         frames > scene_threshold, at most one per MIN_SCENE_GAP seconds (a cut is often
         spread over 2-3 frames, so this avoids near-duplicate frames)
      3) Short clips: if fewer than `min_frames` were found, frames are spread evenly over
         the segment so even a 1-2 s clip gets a timeline
      4) Long videos: capped at `max_frames` (scene cuts kept first, the rest evenly spread) to bound API calls

    Args:
        video_path: path to the video file (.mp4/.avi/.mov/.mkv/.webm, any case)
        interval: seconds between interval-sampled frames
        scene_threshold: sensitivity for scene changes (lower = more frames)
        start: start time in seconds (skip earlier)
        end: end time in seconds (None = full video)
        min_frames / max_frames: lower and upper bound on the number of key frames
    """
    p = Path(video_path)
    if not p.is_file():
        raise SystemExit(f"Video not found: {video_path}")
    if p.suffix.lower() not in SUPPORTED_VIDEO:
        raise SystemExit(f"Unsupported video type '{p.suffix}'. Use one of: {', '.join(sorted(SUPPORTED_VIDEO))}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    end = min(end or duration, duration)
    if start >= end:
        raise SystemExit(f"--start ({start}s) must be before the end of the segment ({end:.1f}s)")
    log.info("Video: %.1fs, %.0f fps, %d frames. Extracting %.1f-%.1fs",
             duration, fps, total_frames, start, end)

    picked: dict[int, tuple[float, np.ndarray, str]] = {}   # frame index -> (time, frame, reason)
    segment: list[tuple[int, float]] = []                    # every frame index in the segment
    prev_gray = None
    last_scene_t = -1e9
    interval_frames = max(1, int(interval * fps))  # >=1 avoids ZeroDivisionError for tiny intervals
    frame_idx = start_idx = int(start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp = frame_idx / fps
        if timestamp > end:
            break
        segment.append((frame_idx, timestamp))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        is_interval = ((frame_idx - start_idx) % interval_frames == 0)   # first frame of the segment is always kept
        is_scene_change = False
        if prev_gray is not None:
            mean_diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
            if mean_diff > scene_threshold and timestamp - last_scene_t >= MIN_SCENE_GAP:
                is_scene_change = True
                last_scene_t = timestamp

        if is_interval or is_scene_change:
            picked[frame_idx] = (timestamp, frame, "scene-change" if is_scene_change else "interval")
        prev_gray = gray
        frame_idx += 1

    # Short clip: top up with evenly spaced frames so the commentary still has a timeline
    if len(picked) < min_frames and segment:
        for idx, ts in _even_subset(segment, min(min_frames, len(segment))):
            if idx not in picked:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    picked[idx] = (ts, frame, "even")
    cap.release()

    frames = [picked[i] for i in sorted(picked)]
    # Drop near-duplicates, preferring scene changes. The gap is 0.5 s, smaller for very short clips.
    seg_dur = len(segment) / fps
    min_gap = min(0.5, seg_dur / (2 * max(min_frames, 1)))
    deduped: list[tuple[float, np.ndarray, str]] = []
    for item in frames:
        if deduped and item[0] - deduped[-1][0] < min_gap:
            if item[2] == "scene-change":
                deduped[-1] = item
            continue
        deduped.append(item)
    # An interval frame within MIN_SCENE_GAP of a scene cut shows the same shot: drop it
    cuts = [t for t, _, r in deduped if r == "scene-change"]
    deduped = [x for x in deduped
               if x[2] == "scene-change" or all(abs(x[0] - c) >= MIN_SCENE_GAP for c in cuts)]
    if len(deduped) > max_frames:
        # Cap: keep scene cuts first (new shots), fill the rest with evenly spread other frames
        log.info("Capping %d key frames to %d", len(deduped), max_frames)
        scene = [x for x in deduped if x[2] == "scene-change"]
        other = [x for x in deduped if x[2] != "scene-change"]
        keep = _even_subset(scene, max_frames) if len(scene) >= max_frames else \
            scene + _even_subset(other, max_frames - len(scene))
        deduped = sorted(keep, key=lambda x: x[0])

    counts = {r: sum(1 for *_, x in deduped if x == r) for r in ("interval", "scene-change", "even")}
    log.info("Extracted %d key frames (%s)", len(deduped),
             ", ".join(f"{v} {k}" for k, v in counts.items() if v))
    return [(ts, frame) for ts, frame, _ in deduped]

def extract_clip(video_path: str, center: float, num_frames: int = 8,
                 span: float = 2.0) -> list[np.ndarray]:
    """Return `num_frames` evenly spaced frames from a `span`-second window around `center`.

    Video action models (TimeSformer) need real motion, i.e. a sequence of different
    frames. The window is clamped to the video bounds, so short clips still work.
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if total else 0.0
    start = max(0.0, min(center - span / 2, duration - span))
    end = min(duration, start + span)
    step = (end - start) / max(num_frames - 1, 1)
    frames = []
    for k in range(num_frames):
        idx = min(int(round((start + k * step) * fps)), max(total - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames


def frame_to_jpeg_bytes(frame: np.ndarray) -> bytes:
    """Encode an OpenCV BGR frame to JPEG bytes (for sending to vision API)."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()

def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS.s (tenths keep short clips readable, e.g. 00:01.2)."""
    tenths = int(round(seconds * 10))
    m, rest = divmod(tenths, 600)
    return f"{m:02d}:{rest // 10:02d}.{rest % 10}"
