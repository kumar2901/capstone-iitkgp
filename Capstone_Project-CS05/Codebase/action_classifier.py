"""Optional TimeSformer action classifier (Kinetics-400 labels); lazy-loaded, needs torch."""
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
    """Classify the action in a short clip of consecutive frames.

    Args:
        frames_window: list of BGR numpy frames (OpenCV format) taken in time order around
            a key frame (see frame_extractor.extract_clip). TimeSformer expects 8 frames.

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
