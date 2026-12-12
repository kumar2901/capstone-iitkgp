"""Pillow compositing: cover-crop resize, template merge, text overlay and logo placement."""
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


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    """Greedy word-wrap: split text into lines whose rendered width fits max_width (measured in pixels)."""
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if not current or draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def fit_text(draw: ImageDraw.ImageDraw, text: str, max_width: int, max_height: int,
             font_size: int = 48, min_size: int = 16):
    """Find the largest font size (<= font_size) whose wrapped text fits in max_width x max_height.

    Returns (font, lines, line_height). Falls back to min_size if nothing larger fits.
    """
    size = font_size
    while True:
        font = _get_font(size)
        lines = _wrap_lines(draw, text, font, max_width)
        line_h = int(size * 1.25)
        too_wide = any(draw.textlength(l, font=font) > max_width for l in lines)
        if (line_h * len(lines) <= max_height and not too_wide) or size <= min_size:
            return font, lines, line_h
        size -= 2


def add_text_overlay(img: Image.Image, text: str,
                     position: str = "bottom",
                     font_size: int = 48,
                     text_color: str = "white",
                     bg_opacity: int = 160) -> Image.Image:
    """Draw ad text on the image with a semi-transparent background strip.

    Text is word-wrapped to the image width and the font shrinks (down to 16 px) until the
    block fits in at most 40% of the image height, so long ad copy is never cut off.
    `position`: "top", "center", or "bottom".
    """
    img = img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    padding = max(12, img.width // 40)
    font, lines, line_h = fit_text(draw, text, img.width - 2 * padding,
                                   int(img.height * 0.4) - 2 * padding, font_size)
    # Position the strip
    strip_h = line_h * len(lines) + 2 * padding
    if position == "top":
        y = 0
    elif position == "center":
        y = (img.height - strip_h) // 2
    else:  # bottom
        y = img.height - strip_h
    # Draw semi-transparent background strip
    draw.rectangle([(0, y), (img.width, y + strip_h)], fill=(0, 0, 0, bg_opacity))
    # Draw each line centered horizontally
    ty = y + padding
    for line in lines:
        tx = (img.width - int(draw.textlength(line, font=font))) // 2
        draw.text((tx, ty), line, font=font, fill=text_color)
        ty += line_h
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


def apply_template(generated: Image.Image, template_path: str,
                   width: int, height: int) -> Image.Image:
    """Composite the generated image behind a template/frame at the requested ad size.

    The template (a frame/layout) is scaled to exactly (width, height) so its borders and
    brand bars stay visible in every format; the generated image is cover-cropped to the same
    size. The template's transparent areas show the generated image; its opaque areas stay on top.
    """
    template = Image.open(template_path).convert("RGBA")
    if template.size != (width, height):
        log.info("Template %dx%d scaled to %dx%d", template.width, template.height, width, height)
        template = template.resize((width, height), Image.LANCZOS)
    generated = resize_to_format(generated, width, height).convert("RGBA")
    result = Image.alpha_composite(generated, template)
    return result.convert("RGB")


def compose_ad(generated: Image.Image, width: int, height: int,
               ad_text: str, logo_path: str | None = None,
               template_path: str | None = None,
               text_position: str = "bottom",
               font_size: int = 48) -> Image.Image:
    """Full compositing pipeline: resize → template → text → logo → final image of exactly width x height."""
    if template_path:
        img = apply_template(generated, template_path, width, height)
    else:
        img = resize_to_format(generated, width, height)
    img = add_text_overlay(img, ad_text, position=text_position, font_size=font_size)
    if logo_path:
        img = add_logo(img, logo_path, max_size=max(60, min(width, height) // 8))
    return img
