"""Generate realistic synthetic road hazard PNG samples for demo & testing.
These images are clearly synthetic and used solely for development/demo workflows.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _asphalt_base(width: int = 800, height: int = 520, seed: int = 42, dusk: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Sky / horizon strip at top 22%
    horizon = int(height * 0.22)
    arr = np.zeros((height, width, 3), dtype=np.float32)

    sky_top = np.array([62, 74, 92] if dusk else [145, 180, 215], dtype=np.float32)
    sky_bot = np.array([96, 102, 114] if dusk else [205, 220, 232], dtype=np.float32)
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        arr[y, :, :] = sky_top * (1 - t) + sky_bot * t

    # Road asphalt gradient
    base_val = 68.0 if dusk else 108.0
    for y in range(horizon, height):
        t = (y - horizon) / max(1, height - horizon)
        shade = base_val - 12.0 * (1 - t)
        arr[y, :, 0] = shade + rng.normal(0, 7.5, width)
        arr[y, :, 1] = shade + 2.0 + rng.normal(0, 7.5, width)
        arr[y, :, 2] = shade + 4.0 + rng.normal(0, 7.5, width)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(img)

    # Shoulder verges
    verge_col = (72, 82, 62) if dusk else (112, 128, 92)
    draw.polygon([(0, horizon), (int(width * 0.16), horizon), (0, height)], fill=verge_col)
    draw.polygon([(width, horizon), (int(width * 0.84), horizon), (width, height)], fill=verge_col)

    # Lane markings (perspective)
    mark_col = (195, 195, 175) if dusk else (238, 238, 220)
    draw.line([(int(width * 0.17), horizon), (int(width * 0.03), height)], fill=mark_col, width=5)
    draw.line([(int(width * 0.83), horizon), (int(width * 0.97), height)], fill=mark_col, width=5)
    for i in range(6):
        t1 = 0.05 + i * 0.16
        t2 = t1 + 0.09
        y1 = int(horizon + (height - horizon) * t1)
        y2 = int(horizon + (height - horizon) * t2)
        draw.line([(width // 2, y1), (width // 2, y2)], fill=(235, 200, 95), width=max(3, int(3 + 6 * t1)))

    # Subtle horizon treeline silhouette
    for x in range(0, width, 36):
        r = random.Random(seed + x).randint(10, 26)
        col = (44, 58, 48) if dusk else (72, 98, 68)
        draw.ellipse([x - r, horizon - r * 1.4, x + r, horizon + 4], fill=col)

    return img


def _draw_pothole(draw: ImageDraw.ImageDraw, cx: int, cy: int, rx: int, ry: int, seed: int = 1):
    rng = random.Random(seed)
    pts_outer = []
    pts_inner = []
    for k in range(18):
        ang = 2 * math.pi * k / 18
        jitter = rng.uniform(0.82, 1.18)
        pts_outer.append((cx + rx * jitter * math.cos(ang), cy + ry * jitter * math.sin(ang)))
        pts_inner.append((cx + rx * 0.65 * jitter * math.cos(ang), cy + ry * 0.62 * jitter * math.sin(ang) + 4))
    draw.polygon(pts_outer, fill=(58, 54, 50), outline=(145, 138, 128))
    draw.polygon(pts_inner, fill=(22, 22, 24))
    # Subtle broken edge aggregate
    for _ in range(35):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.88, 1.14)
        px = cx + rx * d * math.cos(a)
        py = cy + ry * d * math.sin(a)
        sz = rng.randint(1, 3)
        draw.ellipse([px - sz, py - sz, px + sz, py + sz], fill=(135, 130, 122))


def _draw_cracks(draw: ImageDraw.ImageDraw, x0: int, y0: int, segments: int, length: int, angle_base: float, seed: int = 1):
    rng = random.Random(seed)
    x, y = float(x0), float(y0)
    ang = angle_base
    for _ in range(segments):
        ang += rng.uniform(-0.45, 0.45)
        nx = x + math.cos(ang) * length
        ny = y + math.sin(ang) * length
        draw.line([(x, y), (nx, ny)], fill=(26, 26, 28), width=rng.randint(3, 5))
        if rng.random() < 0.45:
            bang = ang + rng.choice([-0.8, 0.8])
            bx = nx + math.cos(bang) * (length * 0.7)
            by = ny + math.sin(bang) * (length * 0.7)
            draw.line([(nx, ny), (bx, by)], fill=(38, 38, 40), width=2)
        x, y = nx, ny


def _draw_waterlogging(draw: ImageDraw.ImageDraw, cx: int, cy: int, rx: int, ry: int):
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(64, 98, 138), outline=(92, 126, 166), width=3)
    draw.ellipse([cx - rx * 0.7, cy - ry * 0.6, cx + rx * 0.6, cy + ry * 0.5], fill=(82, 122, 168))
    draw.arc([cx - rx * 0.5, cy - ry * 0.4, cx + rx * 0.4, cy + ry * 0.3], 20, 160, fill=(175, 210, 240), width=2)


def _draw_manhole(draw: ImageDraw.ImageDraw, cx: int, cy: int, rx: int, ry: int):
    draw.ellipse([cx - rx - 14, cy - ry - 10, cx + rx + 14, cy + ry + 10], fill=(138, 134, 126), outline=(72, 70, 68), width=3)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(14, 14, 18), outline=(52, 50, 48), width=4)
    draw.arc([cx - rx, cy - ry, cx + rx, cy + ry], 190, 350, fill=(64, 62, 60), width=3)


def _draw_debris(draw: ImageDraw.ImageDraw, cx: int, cy: int, seed: int = 7):
    rng = random.Random(seed)
    for _ in range(18):
        ox = rng.randint(-95, 95)
        oy = rng.randint(-38, 42)
        r = rng.randint(8, 22)
        col = rng.choice([(138, 122, 102), (162, 146, 124), (96, 86, 74), (178, 118, 72)])
        pts = [(cx + ox + r * rng.uniform(0.6, 1.2) * math.cos(k * 1.1), cy + oy + r * rng.uniform(0.5, 1.0) * math.sin(k * 1.1)) for k in range(6)]
        draw.polygon(pts, fill=col, outline=(52, 46, 40))


def _stamp_synthetic(img: Image.Image) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([12, 12, 265, 40], fill=(15, 23, 42, 190))
    draw.text((22, 20), "SYNTHETIC SAMPLE ROAD IMAGE", fill=(248, 250, 252, 240))
    return img


def generate_all_samples(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("sample_pothole_large.png", lambda d: (_draw_pothole(d, 410, 360, 125, 62, 11), _draw_pothole(d, 215, 420, 58, 30, 22)), 101, False),
        ("sample_pothole_dup.png", lambda d: (_draw_pothole(d, 422, 355, 120, 60, 11), _draw_pothole(d, 220, 418, 56, 28, 22)), 102, False),
        ("sample_pothole_dusk.png", lambda d: _draw_pothole(d, 380, 370, 108, 54, 33), 205, True),
        ("sample_alligator_crack.png", lambda d: [
            _draw_cracks(d, 220, 310, 8, 42, 0.25, 41),
            _draw_cracks(d, 260, 370, 9, 38, -0.15, 42),
            _draw_cracks(d, 350, 290, 7, 40, 1.15, 43),
            _draw_cracks(d, 480, 315, 8, 36, 1.45, 44),
        ], 303, False),
        ("sample_waterlogging.png", lambda d: (_draw_waterlogging(d, 410, 372, 185, 76), _draw_pothole(d, 595, 310, 45, 22, 55)), 404, False),
        ("sample_open_manhole.png", lambda d: _draw_manhole(d, 395, 365, 68, 42), 505, False),
        ("sample_debris.png", lambda d: _draw_debris(d, 430, 372, 606), 606, False),
        ("sample_clean_road.png", lambda d: None, 707, False),
    ]

    generated: list[Path] = []
    for filename, fn, seed, dusk in specs:
        img = _asphalt_base(800, 520, seed=seed, dusk=dusk)
        draw = ImageDraw.Draw(img)
        fn(draw)
        img = img.filter(ImageFilter.SMOOTH_MORE).filter(ImageFilter.SHARPEN)
        img = _stamp_synthetic(img)
        path = out_dir / filename
        img.save(path, format="PNG")
        generated.append(path)
    return generated


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    paths = generate_all_samples(project_root / "data" / "synthetic_samples")
    print(f"Generated {len(paths)} synthetic sample images:")
    for p in paths:
        print(f"  - {p}")
