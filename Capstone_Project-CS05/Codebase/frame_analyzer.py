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
