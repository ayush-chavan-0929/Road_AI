from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.ml.image_utils import ImageValidationError
from app.models.entities import RoadReport
from app.schemas.api_schemas import (
    AnalyseRequest,
    DetectionOut,
    DuplicateCandidateOut,
    ReportDetailOut,
    ReportSummaryOut,
    ReviewRequest,
    StatusUpdateRequest,
)
from app.services.report_service import (
    analyse_report,
    create_report_from_bytes,
    generate_and_save_brief,
    record_review_action,
    serialize_duplicate_candidate,
    serialize_report_detail,
    serialize_report_summary,
)

router = APIRouter(prefix="/api/v1/reports", tags=["reports"])


@router.post("", response_model=ReportDetailOut, status_code=status.HTTP_201_CREATED)
async def submit_report(
    image: UploadFile = File(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    description: Optional[str] = Form(None),
    location_label: Optional[str] = Form(None),
    location_context: str = Form("standard_road"),
    user_impact: str = Form("moderate"),
    reported_at: Optional[str] = Form(None),
    auto_analyse: bool = Form(True),
    provider: str = Form("auto"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    """Submit a road hazard photograph with coordinates and optional metadata."""
    raw_bytes = await image.read()
    parsed_dt: Optional[datetime] = None
    if reported_at:
        try:
            parsed_dt = datetime.fromisoformat(reported_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid reported_at timestamp: {exc}") from exc

    try:
        report = create_report_from_bytes(
            db=db,
            settings=settings,
            raw_bytes=raw_bytes,
            latitude=latitude,
            longitude=longitude,
            description=description,
            location_label=location_label,
            location_context=location_context,
            user_impact=user_impact,
            reported_at=parsed_dt,
            auto_analyse=auto_analyse,
            provider=provider,
            is_synthetic=False,
        )
    except (ImageValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return serialize_report_detail(report, db, settings.resolved_upload_dir)


@router.get("", response_model=list[ReportSummaryOut])
def list_reports(
    status_filter: Optional[str] = Query(None, alias="status"),
    severity: Optional[str] = Query(None),
    hazard_type: Optional[str] = Query(None),
    min_priority: Optional[float] = Query(None, ge=0, le=100),
    include_synthetic: bool = Query(True),
    search: Optional[str] = Query(None),
    sort: str = Query("priority_desc", pattern="^(priority_desc|newest|severity_desc)$"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    query = db.query(RoadReport)
    if status_filter:
        query = query.filter(RoadReport.status == status_filter)
    if hazard_type:
        query = query.filter(RoadReport.dominant_hazard_type == hazard_type)
    if min_priority is not None:
        query = query.filter(RoadReport.priority_score >= min_priority)
    if not include_synthetic:
        query = query.filter(RoadReport.is_synthetic.is_(False))

    reports = query.all()
    if severity:
        reports = [r for r in reports if (r.reviewer_severity_override or r.overall_severity) == severity]
    if search:
        s = search.lower().strip()
        reports = [
            r for r in reports
            if s in (r.description or "").lower()
            or s in (r.location_label or "").lower()
            or s in (r.dominant_hazard_type or "").lower()
            or s == str(r.report_id)
        ]

    sev_rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    if sort == "newest":
        reports.sort(key=lambda r: r.reported_at, reverse=True)
    elif sort == "severity_desc":
        reports.sort(
            key=lambda r: (
                sev_rank.get(r.reviewer_severity_override or r.overall_severity, 0),
                r.priority_score,
            ),
            reverse=True,
        )
    else:
        reports.sort(key=lambda r: (-r.priority_score, -r.severity_score))

    return [serialize_report_summary(r, settings.resolved_upload_dir) for r in reports]


@router.get("/{report_id}", response_model=ReportDetailOut)
def get_report(
    report_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    report = db.get(RoadReport, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    return serialize_report_detail(report, db, settings.resolved_upload_dir)


@router.post("/{report_id}/analyse", response_model=ReportDetailOut)
def trigger_analysis(
    report_id: int,
    body: AnalyseRequest = AnalyseRequest(),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    try:
        report = analyse_report(db, settings, report_id, provider=body.provider)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return serialize_report_detail(report, db, settings.resolved_upload_dir)


@router.get("/{report_id}/detections", response_model=list[DetectionOut])
def get_report_detections(report_id: int, db: Session = Depends(get_db)):
    report = db.get(RoadReport, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    return report.detections


@router.get("/{report_id}/duplicates", response_model=list[DuplicateCandidateOut])
def get_report_duplicates(
    report_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    report = db.get(RoadReport, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    return [
        serialize_duplicate_candidate(c, db, settings.resolved_upload_dir)
        for c in sorted(report.duplicate_candidates, key=lambda x: -x.combined_score)
    ]


@router.post("/{report_id}/review", response_model=ReportDetailOut)
def review_report(
    report_id: int,
    body: ReviewRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    try:
        report = record_review_action(
            db=db,
            settings=settings,
            report_id=report_id,
            action=body.action,
            reviewer_name=body.reviewer_name,
            remarks=body.remarks,
            severity_override=body.severity_override,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return serialize_report_detail(report, db, settings.resolved_upload_dir)


@router.patch("/{report_id}/status", response_model=ReportDetailOut)
def update_report_status(
    report_id: int,
    body: StatusUpdateRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    action_map = {
        "accepted": "accept",
        "rejected": "reject",
        "resolved": "resolve",
        "under_review": "under_review",
    }
    try:
        report = db.get(RoadReport, report_id)
        if not report:
            raise LookupError("Report not found.")
        if body.status in action_map:
            report = record_review_action(
                db=db,
                settings=settings,
                report_id=report_id,
                action=action_map[body.status],
                reviewer_name=body.reviewer_name,
                remarks=body.remarks,
            )
        else:
            report.status = body.status
            db.commit()
            db.refresh(report)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return serialize_report_detail(report, db, settings.resolved_upload_dir)


@router.post("/{report_id}/summary")
def generate_report_summary(
    report_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    """Generate an evidence-based maintenance brief (uses Gemini free tier when configured)."""
    try:
        brief, source = generate_and_save_brief(db, settings, report_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"report_id": report_id, "summary": brief, "source": source}


@router.delete("/{report_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_report(report_id: int, db: Session = Depends(get_db)):
    report = db.get(RoadReport, report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    db.delete(report)
    db.commit()
    return None
