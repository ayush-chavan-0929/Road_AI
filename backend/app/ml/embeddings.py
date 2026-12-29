from __future__ import annotations

import math
import re
from typing import Iterable, Optional

import numpy as np
from PIL import Image


STOP_WORDS = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "in", "on", "at",
    "to", "for", "of", "with", "near", "by", "from", "this", "that", "it", "there",
    "has", "have", "very", "big", "small", "road", "street",
}


def compute_image_embedding(image: Image.Image) -> list[float]:
    """
    Lightweight, deterministic 112-dim visual embedding using Pillow + NumPy.
    Emphasizes centered spatial structure of the road surface so two different
    photos sharing similar gray asphalt do not trivially score ~0.98.
    Combines:
      - 3x16-bin normalized RGB color histogram (48 dims, weight 0.15)
      - 4x4 zero-mean road-crop luminance grid (16 dims, weight 0.45)
      - 4x4 zero-mean road-crop edge-magnitude grid (16 dims, weight 0.40)
      - 8x4 grayscale dHash sign pattern (32 dims, weight 0.35 -> normalized)
    Provides zero-download candidate retrieval for possible duplicate detection.
    """
    small = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0

    # Color histograms (mild weight so gray asphalt doesn't dominate similarity)
    hists = []
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=16, range=(0.0, 1.0))
        hists.append(hist.astype(np.float32))
    color_vec = np.concatenate(hists)
    color_vec = color_vec / (np.linalg.norm(color_vec) + 1e-8)

    # Focus structural descriptors on the lower 75% road region
    road_gray = arr[32:, :, :].mean(axis=2)  # 96 x 128
    lum_cells = road_gray.reshape(4, 24, 4, 32).mean(axis=(1, 3)).flatten()
    lum_cells = lum_cells - lum_cells.mean()
    lum_vec = lum_cells / (np.linalg.norm(lum_cells) + 1e-8)

    # Road edge-magnitude grid (4x4), zero-centered to discriminate hazard geometry
    gx = np.abs(np.diff(road_gray, axis=1, prepend=road_gray[:, :1]))
    gy = np.abs(np.diff(road_gray, axis=0, prepend=road_gray[:1, :]))
    edge = np.sqrt(gx * gx + gy * gy)
    edge_cells = edge.reshape(4, 24, 4, 32).mean(axis=(1, 3)).flatten()
    edge_cells = edge_cells - edge_cells.mean()
    edge_vec = edge_cells / (np.linalg.norm(edge_cells) + 1e-8)

    # Compact horizontal gradient difference signature (dHash-style, zero-centered)
    tiny = np.asarray(
        image.convert("L").crop((0, int(image.height * 0.25), image.width, image.height)).resize((9, 4), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    diff = (tiny[:, 1:] - tiny[:, :-1]).flatten()
    dhash_vec = np.where(diff >= 0.0, 1.0, -1.0).astype(np.float32)
    dhash_vec = dhash_vec / (np.linalg.norm(dhash_vec) + 1e-8)

    emb = np.concatenate([
        color_vec * 0.15,
        lum_vec * 0.45,
        edge_vec * 0.40,
        dhash_vec * 0.35,
    ])
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    return [round(float(x), 5) for x in emb]


def cosine_similarity(vec_a: Optional[Iterable[float]], vec_b: Optional[Iterable[float]]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    a = np.asarray(list(vec_a), dtype=np.float32)
    b = np.asarray(list(vec_b), dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return round(max(0.0, min(1.0, float(np.dot(a, b) / denom))), 4)


def _tokenize(text: Optional[str]) -> set[str]:
    if not text:
        return set()
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {t for t in tokens if t not in STOP_WORDS}


def text_similarity(text_a: Optional[str], text_b: Optional[str]) -> float:
    """Jaccard/overlap hybrid token similarity in [0, 1]."""
    ta = _tokenize(text_a)
    tb = _tokenize(text_b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    jaccard = inter / float(len(ta | tb))
    dice = (2.0 * inter) / float(len(ta) + len(tb))
    return round(0.5 * jaccard + 0.5 * dice, 4)


def combined_duplicate_score(
    geo_distance_m: float,
    radius_m: float,
    image_sim: float,
    text_sim: float,
    same_hazard: bool,
) -> float:
    """Combine proximity, image similarity, text similarity, and hazard class match."""
    geo_sim = max(0.0, 1.0 - (geo_distance_m / max(1.0, radius_m)))
    # Smooth emphasis on closer distance
    geo_sim = math.sqrt(geo_sim)
    cls_bonus = 1.0 if same_hazard else 0.0
    score = 0.35 * geo_sim + 0.40 * image_sim + 0.15 * text_sim + 0.10 * cls_bonus
    return round(max(0.0, min(1.0, score)), 4)
