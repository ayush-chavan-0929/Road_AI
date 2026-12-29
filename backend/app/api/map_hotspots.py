from __future__ import annotations

from collections import Counter
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.models.entities import DuplicateCandidate, HazardDetection, RoadHotspot, RoadReport
from app.schemas.api_schemas import AnalyticsSummaryOut, HotspotOut, MapReportOut, ReportSummaryOut
from app.services.report_service import _to_public_url, recompute_hotspots, serialize_report_summary

router = APIRouter(prefix="/api/v1", tags=["geospatial"])


@router.get("/map/reports", response_model=list[MapReportOut])
def get_map_reports(
    status_filter: Optional[str] = Query(None, alias="status"),
    severity: Optional[str] = Query(None),
    hazard_type: Optional[str] = Query(None),
    include_synthetic: bool = Query(True),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    query = db.query(RoadReport)
    if status_filter:
        query = query.filter(RoadReport.status == status_filter)
    if hazard_type:
        query = query.filter(RoadReport.dominant_hazard_type == hazard_type)
    if not include_synthetic:
        query = query.filter(RoadReport.is_synthetic.is_(False))

    reports = query.all()
    if severity:
        reports = [r for r in reports if (r.reviewer_severity_override or r.overall_severity) == severity]

    upload_dir = settings.resolved_upload_dir
    return [
        {
            "report_id": r.report_id,
            "latitude": r.latitude,
            "longitude": r.longitude,
            "location_label": r.location_label,
            "dominant_hazard_type": r.dominant_hazard_type,
            "overall_severity": r.reviewer_severity_override or r.overall_severity,
            "priority_score": r.priority_score,
            "status": r.status,
            "detection_count": len(r.detections),
            "image_url": _to_public_url(r.image_path, upload_dir) or "",
            "annotated_image_url": _to_public_url(r.annotated_image_path, upload_dir),
            "reported_at": r.reported_at,
            "is_synthetic": r.is_synthetic,
        }
        for r in reports
    ]


@router.get("/hotspots", response_model=list[HotspotOut])
def get_hotspots(
    refresh: bool = Query(False),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    if refresh or db.query(RoadHotspot).count() == 0:
        return recompute_hotspots(db, settings)
    return db.query(RoadHotspot).order_by(RoadHotspot.priority_score.desc()).all()


@router.get("/priority-queue", response_model=list[ReportSummaryOut])
def get_priority_queue(
    limit: int = Query(25, ge=1, le=200),
    include_resolved: bool = Query(False),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    query = db.query(RoadReport)
    if not include_resolved:
        query = query.filter(RoadReport.status.notin_(["resolved", "rejected"]))
    reports = query.order_by(RoadReport.priority_score.desc()).limit(limit).all()
    return [serialize_report_summary(r, settings.resolved_upload_dir) for r in reports]


@router.get("/analytics/summary", response_model=AnalyticsSummaryOut)
def get_analytics_summary(db: Session = Depends(get_db)):
    reports = db.query(RoadReport).all()
    detections = db.query(HazardDetection).all()
    hotspots = db.query(RoadHotspot).count()
    pending_dups = db.query(DuplicateCandidate).filter(
        DuplicateCandidate.review_status == "pending"
    ).count()

    by_status = dict(Counter(r.status for r in reports))
    by_severity = dict(Counter(r.reviewer_severity_override or r.overall_severity for r in reports))
    by_hazard = dict(Counter(d.hazard_type for d in detections))
    by_mode = dict(Counter(r.analysis_mode for r in reports))
    synthetic_count = sum(1 for r in reports if r.is_synthetic)
    high_priority_count = sum(
        1 for r in reports if r.priority_score >= 65.0 and r.status not in ("resolved", "rejected")
    )
    avg_priority = (
        round(sum(r.priority_score for r in reports) / len(reports), 1)
        if reports
        else 0.0
    )

    return {
        "total_reports": len(reports),
        "synthetic_reports": synthetic_count,
        "real_reports": len(reports) - synthetic_count,
        "total_detections": len(detections),
        "active_hotspots": hotspots,
        "pending_duplicates": pending_dups,
        "high_priority_count": high_priority_count,
        "by_status": by_status,
        "by_severity": by_severity,
        "by_hazard_type": by_hazard,
        "by_analysis_mode": by_mode,
        "avg_priority_score": avg_priority,
    }
