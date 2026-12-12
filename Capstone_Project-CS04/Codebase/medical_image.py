"""Medical image loading: PNG/JPEG/WEBP/BMP via Pillow, DICOM via pydicom, optional OpenCV contrast.

DICOM: pixel data is windowed with the file's VOI LUT / window settings, MONOCHROME1 is
inverted (so bone is white), and multi-frame studies use the middle frame. Only an
allow-list of header fields (modality, body part, view, sex, age) is passed on as text;
identifying tags (patient name, ID, birth date, institution...) are never read out.
Note: text burned into the pixels themselves is not removed (would need OCR).
"""
import logging
from pathlib import Path

from PIL import Image

log = logging.getLogger(__name__)

IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DICOM_FORMATS = {".dcm", ".dicom"}
SUPPORTED_FORMATS = IMAGE_FORMATS | DICOM_FORMATS
# Header fields that help interpretation and do not identify the patient
DICOM_SAFE_TAGS = ("Modality", "BodyPartExamined", "ViewPosition", "PatientSex", "PatientAge")
CLAHE_CLIP_LIMIT = 2.0      # contrast limit: higher = stronger local contrast, more noise
CLAHE_TILE_GRID = (8, 8)    # local regions; 8x8 is the common default for radiographs


def _safe_age(age: str) -> str:
    """DICOM age like '093Y' -> '90+Y' above 89 (identifying), else unchanged."""
    if age[:3].isdigit() and age.endswith("Y") and int(age[:3]) > 89:
        return "90+Y"
    return age


def _dicom_to_image(path: Path) -> tuple[Image.Image, str]:
    """Read a DICOM file -> (8-bit grayscale image, de-identified header note)."""
    import numpy as np
    import pydicom
    from pydicom.pixels import apply_voi_lut

    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array
    if getattr(ds, "NumberOfFrames", 1) > 1:
        pixels = pixels[len(pixels) // 2]           # middle slice of a multi-frame study
    pixels = apply_voi_lut(pixels, ds).astype(np.float32)
    low, high = float(pixels.min()), float(pixels.max())
    pixels = (pixels - low) / (high - low or 1.0) * 255.0
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        pixels = 255.0 - pixels                     # MONOCHROME1 stores bone as dark
    fields = {tag: str(ds.get(tag)) for tag in DICOM_SAFE_TAGS if ds.get(tag)}
    if "PatientAge" in fields:
        fields["PatientAge"] = _safe_age(fields["PatientAge"])
    note = ", ".join(f"{k}={v}" for k, v in fields.items())
    return Image.fromarray(pixels.astype(np.uint8)), note  # 2-D uint8 -> 8-bit grayscale


def enhance_contrast(img: Image.Image) -> Image.Image:
    """CLAHE (OpenCV) on the luminance channel: brings out faint opacities in X-rays/MRIs."""
    import cv2
    import numpy as np
    gray = np.array(img.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return Image.fromarray(clahe.apply(gray))


def load_image(image_path: str, enhance: bool = False) -> tuple[Image.Image, str]:
    """Load any supported medical image -> (RGB image, header note; '' for non-DICOM files)."""
    path = Path(image_path)
    if not path.is_file():
        raise SystemExit(f"Image not found: {image_path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise SystemExit(f"Unsupported format {path.suffix}. Use: {sorted(SUPPORTED_FORMATS)}")
    if suffix in DICOM_FORMATS:
        img, note = _dicom_to_image(path)
        log.info("DICOM loaded (%s); identifying header tags not used", note or "no safe tags")
    else:
        img, note = Image.open(path), ""
    if enhance:
        img = enhance_contrast(img)
        log.info("Contrast enhanced with CLAHE (clip %.1f, grid %s)", CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID)
    return img.convert("RGB"), note
