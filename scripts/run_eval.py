"""Reproducible evaluation script for RoadGuard AI.
Compares:
  1. Confidence-only ranking baseline
  2. Full explainable prioritisation (severity + repeat reports + recency + location context)
Also evaluates local CV baseline screening and perceptual duplicate retrieval on synthetic samples.
Outputs docs/evaluation_report.md.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from app.ml.detector import LocalCVBaselineDetector  # noqa: E402
from app.ml.embeddings import compute_image_embedding, cosine_similarity  # noqa: E402
from app.ml.prioritizer import compute_priority_score  # noqa: E402
from app.ml.severity import compute_detection_severity  # noqa: E402
from generate_sample_images import generate_all_samples  # noqa: E402


def spearman_rank_corr(a: list[float], b: list[float]) -> float:
    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: -vals[i])
        r = [0.0] * len(vals)
        for pos, idx in enumerate(order):
            r[idx] = float(pos + 1)
        return r

    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    if n < 2:
        return 0.0
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return round(1.0 - (6.0 * d2) / (n * (n * n - 1)), 3)


def main() -> None:
    sample_dir = PROJECT_ROOT / "data" / "synthetic_samples"
    if len(list(sample_dir.glob("sample_*.png"))) < 6:
        generate_all_samples(sample_dir)

    detector = LocalCVBaselineDetector()
    now = datetime.now(timezone.utc)

    # Synthetic benchmark cases (clearly labeled synthetic — NOT real-world accuracy claims)
    cases = [
        {"file": "sample_open_manhole.png", "has_hazard": True, "expected_rank_score": 98, "repeat": 2, "days_ago": 0.5, "ctx": "school_hospital_zone", "impact": "severe"},
        {"file": "sample_pothole_large.png", "has_hazard": True, "expected_rank_score": 88, "repeat": 3, "days_ago": 0.6, "ctx": "intersection_crossing", "impact": "severe"},
        {"file": "sample_pothole_dup.png", "has_hazard": True, "expected_rank_score": 85, "repeat": 3, "days_ago": 0.2, "ctx": "intersection_crossing", "impact": "severe"},
        {"file": "sample_waterlogging.png", "has_hazard": True, "expected_rank_score": 72, "repeat": 1, "days_ago": 2.0, "ctx": "highway_arterial", "impact": "moderate"},
        {"file": "sample_alligator_crack.png", "has_hazard": True, "expected_rank_score": 58, "repeat": 1, "days_ago": 4.0, "ctx": "highway_arterial", "impact": "moderate"},
        {"file": "sample_pothole_dusk.png", "has_hazard": True, "expected_rank_score": 52, "repeat": 0, "days_ago": 6.5, "ctx": "market_transit_hub", "impact": "moderate"},
        {"file": "sample_debris.png", "has_hazard": True, "expected_rank_score": 38, "repeat": 0, "days_ago": 9.0, "ctx": "market_transit_hub", "impact": "minor"},
        {"file": "sample_clean_road.png", "has_hazard": False, "expected_rank_score": 5, "repeat": 0, "days_ago": 11.5, "ctx": "low_traffic_lane", "impact": "none"},
    ]

    tp = fp = fn = tn = 0
    embeddings: dict[str, list[float]] = {}
    conf_scores: list[float] = []
    full_scores: list[float] = []
    gold_scores: list[float] = []
    rows_md: list[str] = []

    for c in cases:
        img_path = sample_dir / c["file"]
        img = Image.open(img_path).convert("RGB")
        embeddings[c["file"]] = compute_image_embedding(img)
        res = detector.detect(img)
        predicted_hazard = len(res.detections) > 0

        if c["has_hazard"] and predicted_hazard:
            tp += 1
        elif not c["has_hazard"] and predicted_hazard:
            fp += 1
        elif c["has_hazard"] and not predicted_hazard:
            fn += 1
        else:
            tn += 1

        max_conf = max((d.confidence for d in res.detections), default=0.0)
        top_sev_score = 0.0
        top_sev_lvl = "none"
        for d in res.detections:
            lvl, s_score, _ = compute_detection_severity(
                d.hazard_type, d.bbox, img.width, img.height, len(res.detections), c["impact"]
            )
            if s_score >= top_sev_score:
                top_sev_score = s_score
                top_sev_lvl = lvl

        p_score, _ = compute_priority_score(
            severity_level=top_sev_lvl,
            severity_score=top_sev_score,
            repeat_report_count=c["repeat"],
            reported_at=now - timedelta(days=c["days_ago"]),
            location_context=c["ctx"],
            reviewer_confirmed=False,
            now=now,
        )

        conf_scores.append(round(max_conf * 100, 1))
        full_scores.append(p_score)
        gold_scores.append(float(c["expected_rank_score"]))

        rows_md.append(
            f"| `{c['file']}` | {len(res.detections)} | {max_conf:.2f} | {top_sev_lvl} ({top_sev_score}) | {p_score} | {c['expected_rank_score']} |"
        )

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Duplicate similarity test: pothole_large vs pothole_dup (near-duplicate) vs clean_road (negative)
    sim_pos = cosine_similarity(embeddings["sample_pothole_large.png"], embeddings["sample_pothole_dup.png"])
    sim_neg = cosine_similarity(embeddings["sample_pothole_large.png"], embeddings["sample_clean_road.png"])

    rho_conf = spearman_rank_corr(conf_scores, gold_scores)
    rho_full = spearman_rank_corr(full_scores, gold_scores)

    report = f"""# RoadGuard AI — Reproducible Evaluation Report (Synthetic Benchmark)

> **Important disclaimer:** Results below are computed on **8 synthetic sample images** generated by `scripts/generate_sample_images.py` solely to verify pipeline integrity and compare baseline vs full-pipeline ranking logic. **Do not report these figures as real-world detection accuracy.** Replace with a held-out split of real labelled road data (e.g., RDD2022 + local validation set) and reviewer severity labels before making empirical claims.

Generated at: `{now.strftime('%Y-%m-%d %H:%M UTC')}`

## 1. Local CV Baseline — Image-Level Hazard Screening

| Metric | Value |
|---|---|
| True Positives (TP) | {tp} |
| False Positives (FP) | {fp} |
| False Negatives (FN) | {fn} |
| True Negatives (TN) | {tn} |
| Precision | {precision:.3f} |
| Recall | {recall:.3f} |
| F1-score | {f1:.3f} |

## 2. Ranking Comparison (Research Question Baseline)

Spearman rank correlation against synthetic human triage ordering:

- **Confidence-only baseline** (`max(confidence) * 100`): **rho = {rho_conf}**
- **RoadGuard full prioritisation** (`0.40*severity + 0.25*repeat + 0.20*recency + 0.15*context`): **rho = {rho_full}**

| Synthetic Sample | Detections | Max Conf | Severity | Priority Score | Target Rank Score |
|---|---:|---:|---|---:|---:|
{chr(10).join(rows_md)}

## 3. Duplicate Image Embedding Check

- Near-duplicate pair (`sample_pothole_large.png` vs `sample_pothole_dup.png`): **cosine similarity = {sim_pos:.4f}**
- Unrelated pair (`sample_pothole_large.png` vs `sample_clean_road.png`): **cosine similarity = {sim_neg:.4f}**
- Separation margin: **{sim_pos - sim_neg:.4f}**

## 4. Next Steps for Real-World Evaluation

1. Download and audit a licensed real dataset such as **RDD2022** (`https://github.com/sekilab/RoadDamageDetector`).
2. Benchmark `GeminiHazardDetector` (Google AI Studio free tier) and a fine-tuned YOLO detector on a stratified held-out split (mAP@0.5, per-class Precision/Recall/F1).
3. Collect dual-reviewer severity labels and report weighted F1 and inter-reviewer agreement (Cohen's kappa).
4. Evaluate duplicate retrieval using Precision@K, Recall@K, and reviewer confirmation rate.
"""

    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "evaluation_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"  Screening F1={f1:.3f} | Rank rho (conf-only={rho_conf} vs full={rho_full}) | Dup margin={sim_pos - sim_neg:.4f}")


if __name__ == "__main__":
    main()
