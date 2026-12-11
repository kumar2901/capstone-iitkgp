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
