# Data Directory

- `raw/` — Place licensed external datasets here (e.g., Road Damage Dataset / RDD2022 from https://github.com/sekilab/RoadDamageDetector). Never commit private/raw datasets.
- `processed/` — Cleaned train/val/test splits and dataset audit summaries.
- `synthetic_samples/` — Generated synthetic road-hazard PNG images used strictly for development, smoke testing, and demo seeding (`is_synthetic=true`).
- `uploads/` — Controlled runtime image storage (EXIF metadata stripped on upload + annotated bounding-box previews). Excluded from Git.

> Do not report results computed on `synthetic_samples/` as real-world detection accuracy.
