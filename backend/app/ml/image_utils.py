from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError


ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
SEVERITY_COLORS = {
    "high": (229, 57, 53),      # Crimson red
    "medium": (251, 140, 0),    # Amber orange
    "low": (46, 160, 67),       # Leaf green
    "none": (100, 116, 139),    # Slate
}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security or format checks."""


def validate_and_sanitize_image(
    raw_bytes: bytes,
    max_mb: int = 10,
    max_dimension: int = 4096,
) -> tuple[Image.Image, str, dict]:
    """
    Validate format, size, dimensions, fix EXIF orientation, and strip EXIF metadata.
    Returns (sanitized_rgb_image, quality_note, metadata).
    """
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    max_bytes = max_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"File exceeds maximum allowed size of {max_mb} MB.")

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        # Re-open after verify() since verify() closes/invalidates the stream pointer
        img = Image.open(io.BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("Invalid or corrupted image file.") from exc

    fmt = (img.format or "").upper()
    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG, WEBP."
        )

    width, height = img.size
    if width < 64 or height < 64:
        raise ImageValidationError(f"Image too small ({width}x{height}). Minimum is 64x64 pixels.")
    if width > max_dimension or height > max_dimension:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) exceed max {max_dimension}px."
        )

    had_exif = bool(img.getexif())
    # Apply orientation before dropping EXIF metadata
    img = ImageOps.exif_transpose(img).convert("RGB")

    # Assess basic image quality (brightness & blur proxy)
    quality_note = assess_image_quality(img)
    if had_exif:
        exif_msg = "EXIF metadata stripped for privacy."
        quality_note = f"{quality_note} {exif_msg}".strip() if quality_note else exif_msg

    # Create a clean pixel-only copy so no EXIF/ICC/comment metadata survives
    clean = Image.new("RGB", img.size)
    clean.paste(img)

    meta = {
        "original_format": fmt,
        "width": clean.width,
        "height": clean.height,
        "had_exif": had_exif,
    }
    return clean, quality_note, meta


def assess_image_quality(image: Image.Image) -> str:
    """Flag dark, overexposed, or very blurry road photos for reviewer awareness."""
    gray = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32)
    mean_lum = float(gray.mean())
    # Laplacian-like variance using finite differences
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(lap.var())

    notes = []
    if mean_lum < 45:
        notes.append("Low-light image detected; detection recall may be reduced.")
    elif mean_lum > 220:
        notes.append("Overexposed image detected; surface details may be washed out.")
    if sharpness < 120:
        notes.append("Image appears blurry or low-contrast; recommend human review.")
    return " ".join(notes)


def save_sanitized_image(image: Image.Image, upload_dir: Path, prefix: str = "report") -> Path:
    upload_dir.mkdir(parents=True, exist_ok=True)
    # Resize huge images down slightly for fast storage and inference while keeping aspect ratio
    work = image.copy()
    if max(work.size) > 1600:
        work.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.jpg"
    out_path = upload_dir / filename
    work.save(out_path, format="JPEG", quality=88, optimize=True)
    return out_path


def image_to_jpeg_bytes(image: Image.Image, max_side: int = 1024, quality: int = 85) -> bytes:
    work = image.copy()
    if max(work.size) > max_side:
        work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def render_annotated_image(
    image: Image.Image,
    detections: Iterable[dict],
    out_path: Path,
) -> Path:
    """Draw color-coded bounding boxes and labels (type, severity, confidence) on a copy."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    w, h = canvas.size
    stroke = max(2, min(w, h) // 180)
    font_size = max(12, min(w, h) // 42)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    for det in detections:
        bbox = det.get("bbox") or [0, 0, 0, 0]
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))

        sev = (det.get("severity") or "low").lower()
        rgb = SEVERITY_COLORS.get(sev, SEVERITY_COLORS["none"])

        # Semi-transparent fill + crisp border
        draw.rectangle([x1, y1, x2, y2], fill=(*rgb, 38), outline=(*rgb, 255), width=stroke)

        label = f"{det.get('hazard_type', 'hazard')} | {sev.upper()} | conf {float(det.get('confidence', 0.0)):.2f}"
        text_box = draw.textbbox((0, 0), label, font=font)
        tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
        pad = 4
        ly1 = max(0, y1 - th - 2 * pad)
        ly2 = ly1 + th + 2 * pad
        lx2 = min(w, x1 + tw + 2 * pad)
        draw.rectangle([x1, ly1, lx2, ly2], fill=(*rgb, 235))
        draw.text((x1 + pad, ly1 + pad), label, fill=(255, 255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88, optimize=True)
    return out_path
