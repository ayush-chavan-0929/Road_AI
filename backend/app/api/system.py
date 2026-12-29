from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.database import get_db
from app.ml.prioritizer import LOCATION_CONTEXT_SCORES, PRIORITY_WEIGHTS
from app.ml.severity import CATEGORY_WEIGHT, RUBRIC_WEIGHTS
from app.core.constants import REPORT_STATUSES, SUPPORTED_HAZARD_TYPES
from app.models.entities import DuplicateCandidate
from app.schemas.api_schemas import DuplicateReviewRequest
from app.services.report_service import serialize_duplicate_candidate
from app.services.seed_service import seed_demo_data

router = APIRouter(prefix="/api/v1", tags=["system"])


@router.get("/health")
def health_check(settings: Settings = Depends(get_settings)):
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "database_backend": "sqlite" if settings.is_sqlite else "postgresql",
        "gemini_configured": settings.gemini_configured,
        "gemini_model": settings.gemini_model,
        "gemini_model_chain": settings.gemini_model_chain,
        "detector_provider": settings.detector_provider,
        "effective_mode": "gemini_vision"
        if (settings.gemini_configured and settings.detector_provider != "baseline")
        else "local_cv_baseline",
    }


@router.get("/config")
def get_public_config(settings: Settings = Depends(get_settings)):
    return {
        "supported_hazard_types": SUPPORTED_HAZARD_TYPES,
        "report_statuses": REPORT_STATUSES,
        "location_contexts": list(LOCATION_CONTEXT_SCORES.keys()),
        "severity_rubric_weights": RUBRIC_WEIGHTS,
        "severity_category_weights": CATEGORY_WEIGHT,
        "priority_weights": PRIORITY_WEIGHTS,
        "max_upload_mb": settings.max_upload_mb,
        "duplicate_radius_meters": settings.duplicate_radius_meters,
        "hotspot_radius_meters": settings.hotspot_radius_meters,
        "gemini_configured": settings.gemini_configured,
        "gemini_model": settings.gemini_model,
        "detector_provider": settings.detector_provider,
    }


@router.get("/duplicates")
def list_pending_duplicates(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    cands = (
        db.query(DuplicateCandidate)
        .filter(DuplicateCandidate.review_status == "pending")
        .order_by(DuplicateCandidate.combined_score.desc())
        .all()
    )
    return [serialize_duplicate_candidate(c, db, settings.resolved_upload_dir) for c in cands]


@router.post("/duplicates/{candidate_id}/review")
def review_duplicate_candidate(
    candidate_id: int,
    body: DuplicateReviewRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    cand = db.get(DuplicateCandidate, candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail="Duplicate candidate not found.")
    cand.review_status = body.review_status
    db.commit()
    db.refresh(cand)
    return serialize_duplicate_candidate(cand, db, settings.resolved_upload_dir)


@router.post("/admin/seed")
def trigger_seed_demo_data(
    force: bool = False,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    added = seed_demo_data(db, settings, force=force)
    return {"seeded_reports": added, "is_synthetic": True}


@router.get("/evaluation/report")
def get_evaluation_report():
    eval_path = PROJECT_ROOT / "docs" / "evaluation_report.md"
    if not eval_path.exists():
        return {"exists": False, "markdown": "Run `python scripts/run_eval.py` to generate evaluation metrics."}
    return {"exists": True, "markdown": eval_path.read_text(encoding="utf-8")}


@router.get("/gemini/test")
def test_gemini_connection(settings: Settings = Depends(get_settings)):
    """Verify live Google AI Studio (MakerSuite) Gemini free-tier connectivity."""
    if not settings.gemini_configured:
        return {
            "ok": False,
            "message": "GEMINI_API_KEY is not set in .env. Obtain a free key from https://aistudio.google.com/app/apikey.",
        }
    try:
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key.strip())
        last_err = None
        for model_name in settings.gemini_model_chain:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents="Reply with exactly: OK",
                )
                return {
                    "ok": True,
                    "model_used": model_name,
                    "reply": (resp.text or "").strip()[:40],
                }
            except Exception as inner:
                last_err = inner
                if any(k in str(inner).lower() for k in ("404", "not found", "unsupported", "deprecated")):
                    continue
                raise
        return {"ok": False, "message": f"All fallback models failed: {last_err}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)[:300]}
