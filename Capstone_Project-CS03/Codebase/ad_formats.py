"""Ad format presets (Instagram, Facebook banner, Story) and size resolution."""
AD_FORMATS = {
    "instagram":       {"width": 1080, "height": 1080, "label": "Instagram Post (1:1)"},
    "facebook-banner": {"width": 1200, "height": 628,  "label": "Facebook Banner (1.91:1)"},
    "story":           {"width": 1080, "height": 1920, "label": "Story (9:16)"},
}

def get_size(format_name: str | None, width: int | None, height: int | None) -> tuple[int, int]:
    """Return (width, height) from a preset name or custom values. Default: instagram."""
    if width and height:
        return (width, height)
    fmt = AD_FORMATS.get(format_name or "instagram")
    if not fmt:
        raise SystemExit(f"Unknown format. Choices: {', '.join(AD_FORMATS)}")
    return (fmt["width"], fmt["height"])
