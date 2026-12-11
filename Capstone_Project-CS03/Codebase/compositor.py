# compositor.py
import logging
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

log = logging.getLogger(__name__)

# Try to use a system font; fall back to Pillow's default
def _get_font(size: int = 48) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bold sans-serif font at the given size."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",           # macOS
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
        "C:/Windows/Fonts/arialbd.ttf",                  # Windows
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()   # last resort (small bitmap font)


def resize_to_format(img: Image.Image, width: int, height: int) -> Image.Image:
    """Resize and center-crop the image to exactly (width, height).

    Uses cover-crop: scale so the image covers the target, then crop the center.
    This avoids stretching or black bars.
    """
    # Scale to cover
    scale = max(width / img.width, height / img.height)
    new_w, new_h = int(img.width * scale), int(img.height * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    # Center crop
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return img.crop((left, top, left + width, top + height))


def add_text_overlay(img: Image.Image, text: str,
                     position: str = "bottom",
                     font_size: int = 48,
                     text_color: str = "white",
                     bg_opacity: int = 160) -> Image.Image:
    """Draw ad text on the image with a semi-transparent background strip.

    `position`: "top", "center", or "bottom".
    """
    img = img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _get_font(font_size)
    # Measure text
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Position the strip
    padding = 20
    strip_h = th + 2 * padding
    if position == "top":
        y = 0
    elif position == "center":
        y = (img.height - strip_h) // 2
    else:  # bottom
        y = img.height - strip_h
    # Draw semi-transparent background strip
    draw.rectangle([(0, y), (img.width, y + strip_h)], fill=(0, 0, 0, bg_opacity))
    # Draw text centered in the strip
    tx = (img.width - tw) // 2
    ty = y + padding
    draw.text((tx, ty), text, font=font, fill=text_color)
    return Image.alpha_composite(img, overlay).convert("RGB")


def add_logo(img: Image.Image, logo_path: str,
             position: str = "top-right",
             max_size: int = 120) -> Image.Image:
    """Paste a logo image (with transparency) onto the ad."""
    logo = Image.open(logo_path).convert("RGBA")
    # Scale logo to max_size keeping aspect ratio
    logo.thumbnail((max_size, max_size), Image.LANCZOS)
    margin = 20
    if "right" in position:
        x = img.width - logo.width - margin
    else:
        x = margin
    if "bottom" in position:
        y = img.height - logo.height - margin
    else:
        y = margin
    img = img.convert("RGBA")
    img.paste(logo, (x, y), logo)   # logo's alpha channel used as mask
    return img.convert("RGB")


def apply_template(generated: Image.Image, template_path: str) -> Image.Image:
    """Composite the generated image onto a template/background image.

    The template is loaded and the generated image is resized to fit, then pasted
    at center. If the template has transparency, the generated image shows through.
    """
    template = Image.open(template_path).convert("RGBA")
    generated = resize_to_format(generated, template.width, template.height)
    generated = generated.convert("RGBA")
    # Put generated behind template (template's transparent areas show the generated image)
    result = Image.alpha_composite(generated, template)
    return result.convert("RGB")


def compose_ad(generated: Image.Image, width: int, height: int,
               ad_text: str, logo_path: str | None = None,
               template_path: str | None = None,
               text_position: str = "bottom",
               font_size: int = 48) -> Image.Image:
    """Full compositing pipeline: resize → template → text → logo → final PNG."""
    if template_path:
        img = apply_template(generated, template_path)
    else:
        img = resize_to_format(generated, width, height)
    img = add_text_overlay(img, ad_text, position=text_position, font_size=font_size)
    if logo_path:
        img = add_logo(img, logo_path)
    return img
