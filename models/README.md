# Models Directory

RoadGuard AI separates model inference from business logic under `backend/app/ml/detector.py`:

1. **Google Gemini Vision (`gemini_vision`)** — Default when `GEMINI_API_KEY` is configured via Google AI Studio (formerly MakerSuite) free tier (`https://aistudio.google.com/app/apikey`). Configurable via `GEMINI_MODEL` and `GEMINI_FALLBACK_MODELS`.
2. **Local CV Baseline (`local_cv_baseline`)** — Deterministic NumPy + Pillow detector used as a reproducible baseline and offline/rate-limit fallback.
3. **Custom Fine-Tuned YOLO (optional future upgrade)** — Drop trained weights (e.g., `best.pt` trained on RDD2022) here without committing large `.pt`/`.onnx` files to Git.

> Note: Detector **confidence** represents model certainty only, NOT physical hazard severity. Severity is computed separately using the documented rubric in `backend/app/ml/severity.py`.
