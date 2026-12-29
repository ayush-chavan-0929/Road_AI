# RoadGuard AI

An intelligent computer-vision and geospatial web application for road-hazard detection, explainable severity estimation, duplicate-report screening, hotspot mapping, and maintenance-priority ranking.

Built directly from [RoadGuard_AI_Detailed_Plan.md](plan_md/RoadGuard_AI_Detailed_Plan.md) with **Google Gemini (Google AI Studio / MakerSuite free tier)** for multimodal vision detection and evidence-based reviewer briefs — plus a deterministic local CV baseline fallback so everything runs out of the box with zero API key or Docker required.

## Quick Start (Windows / No Docker or Node.js required)

```powershell
# 1. Start the app (auto-creates .env, SQLite DB, and clearly labeled synthetic demo reports)
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

Then open:
- **Dashboard & Map:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs

## Enable Google Gemini Free Tier (Google AI Studio / MakerSuite)

1. Generate a free API key at https://aistudio.google.com/app/apikey
2. Open `.env` (copied from `.env.example`) and set:
   ```env
   GEMINI_API_KEY=your_free_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_FALLBACK_MODELS=gemini-flash-latest,gemini-3.8-flash
   DETECTOR_PROVIDER=auto
   ```
3. Restart the server and click **Test Gemini Connection** under **Evaluation & AI** in the dashboard.

When `GEMINI_API_KEY` is blank or rate-limited, RoadGuard AI automatically falls back to `local_cv_baseline` and notes the active mode clearly in the UI.

## Key Features

- **Safe image ingestion:** Format/size/dimension validation, EXIF orientation fix, automatic **EXIF stripping for privacy**, and low-light/blur quality warnings.
- **Multimodal road-hazard detection:** Supports `pothole`, `damaged_surface`, `longitudinal_crack`, `transverse_crack`, `alligator_crack`, `open_manhole`, `waterlogging`, and `debris` with color-coded bounding-box overlays.
- **Decoupled severity vs confidence:** Model confidence indicates prediction certainty only; severity is calculated separately via an explainable rubric (`relative_size`, `road_position`, `category_risk`, `hazard_count`, `user_impact`).
- **Duplicate candidate screening:** Geospatial radius + time window + 112-dim perceptual/edge/dHash image embedding cosine similarity + token text similarity. Candidates require **human confirmation** (never auto-deleted).
- **Geospatial hotspot clustering:** Pure-Python DBSCAN-style Haversine density clustering rendering GeoJSON risk polygons on Leaflet.
- **Explainable priority queue:** `0.40 × severity + 0.25 × repeat_reports + 0.20 × recency + 0.15 × location_context` with visual factor breakdowns.
- **Human-in-the-loop review:** Accept, reject, resolve, override severity, add inspection remarks, and inspect full review audit history.
- **PostgreSQL + PostGIS ready:** Switch `DATABASE_URL` or run `docker compose up --build` for production-style deployment.

## Run Evaluation & Tests

```powershell
# Generate reproducible evaluation report (docs/evaluation_report.md)
python scripts/run_eval.py

# Run unit & API integration tests (uses unittest — no extra install needed)
$env:PYTHONPATH="backend"
python -m unittest discover -s backend/tests -v
```

## Responsible Use Notice

- RoadGuard AI is a **hazard reporting and prioritisation aid**, not a calibrated accident prediction system.
- Seeded demo reports are explicitly flagged `is_synthetic: true` and marked `SYNTHETIC` in the UI. Do not report synthetic benchmark metrics as real-world performance.
