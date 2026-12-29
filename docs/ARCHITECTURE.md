# RoadGuard AI — Architecture

```text
Citizen / Reviewer Browser
          |
          v
Zero-Build Web Dashboard (HTML/CSS/ES6 + Leaflet + Chart.js)
          |
          v
FastAPI Backend (/api/v1/*)
   |                 |
   v                 v
Image Validation   Coordinate Validation
(EXIF stripped)    (WGS84 bounds check)
   |
   v
Road Hazard Detection (backend/app/ml/detector.py)
  ├─ Google Gemini Vision (AI Studio / MakerSuite Free Tier)
  └─ Local CV Baseline (offline / fallback / comparison)
   |
   v
Explainable Severity Rubric (independent of model confidence!)
  0.35 relative size + 0.15 road position + 0.25 category risk
  + 0.10 hazard count + 0.15 user-reported impact
   |
   v
Duplicate Candidate Search (geo radius + 112-d image embedding + text overlap)
   |
   v
Maintenance Priority Engine
  0.40 severity + 0.25 repeat reports + 0.20 recency + 0.15 location context
   |
   v
SQLAlchemy Database (SQLite local default / PostgreSQL + PostGIS via Docker)
   ├─ users
   ├─ road_reports
   ├─ hazard_detections
   ├─ duplicate_candidates
   ├─ road_hotspots
   └─ review_actions
```

## Core API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/reports` | Submit image + coordinates (auto-analyses by default) |
| GET | `/api/v1/reports` | List, search, filter, and sort reports |
| GET | `/api/v1/reports/{id}` | Full report detail, detections, duplicates, audit log |
| POST | `/api/v1/reports/{id}/analyse` | Re-run detection (`auto`, `gemini`, or `baseline`) |
| GET | `/api/v1/reports/{id}/detections` | Detection list for a report |
| GET | `/api/v1/reports/{id}/duplicates` | Candidate duplicates for a report |
| POST | `/api/v1/reports/{id}/review` | Human review action and/or severity override |
| PATCH | `/api/v1/reports/{id}/status` | Update report lifecycle status |
| POST | `/api/v1/reports/{id}/summary` | Generate evidence-based Gemini maintenance brief |
| GET | `/api/v1/map/reports` | Lightweight map markers with filters |
| GET | `/api/v1/hotspots` | Clustered GeoJSON hotspot zones |
| GET | `/api/v1/priority-queue` | Ranked inspection queue |
| GET | `/api/v1/duplicates` | Pending duplicate candidates |
| POST | `/api/v1/duplicates/{id}/review` | Confirm or dismiss a duplicate candidate |
| GET | `/api/v1/analytics/summary` | Dashboard KPIs & distributions |
| GET | `/api/v1/gemini/test` | Verify live Gemini free-tier API connectivity |
| GET | `/api/v1/health` | Engine status & active model |
