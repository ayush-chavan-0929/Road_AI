from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from PIL import Image
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ml.detector import generate_maintenance_brief, run_hazard_detection
from app.ml.embeddings import (
    combined_duplicate_score,
    compute_image_embedding,
    cosine_similarity,
    text_similarity,
)
from app.ml.hotspots import cluster_hotspots
from app.ml.image_utils import (
    render_annotated_image,
    save_sanitized_image,
    validate_and_sanitize_image,
)
from app.ml.prioritizer import compute_priority_score
from app.ml.severity import compute_detection_severity
from app.models.entities import (
    DuplicateCandidate,
    HazardDetection,
    ReviewAction,
    RoadHotspot,
    RoadReport,
)
from app.utils.geo import haversine_meters, validate_coordinates


SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def _to_public_url(path_str: Optional[str], upload_dir: Path) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    try:
        rel = p.resolve().relative_to(upload_dir.resolve())
        return f"/uploads/{rel.as_posix()}"
    except ValueError:
        return f"/uploads/{p.name}"


def serialize_report_summary(report: RoadReport, upload_dir: Path) -> dict:
    pending_dups = sum(1 for d in report.duplicate_candidates if d.review_status == "pending")
    return {
        "report_id": report.report_id,
        "latitude": report.latitude,
        "longitude": report.longitude,
        "location_label": report.location_label,
        "location_context": report.location_context,
        "description": report.description,
        "user_impact": report.user_impact,
        "image_url": _to_public_url(report.image_path, upload_dir) or "",
        "annotated_image_url": _to_public_url(report.annotated_image_path, upload_dir),
        "reported_at": report.reported_at,
        "status": report.status,
        "overall_severity": report.reviewer_severity_override or report.overall_severity,
        "severity_score": report.severity_score,
        "reviewer_severity_override": report.reviewer_severity_override,
        "dominant_hazard_type": report.dominant_hazard_type,
        "priority_score": report.priority_score,
        "priority_breakdown": report.priority_breakdown,
        "analysis_mode": report.analysis_mode,
        "model_version": report.model_version,
        "data_quality_note": report.data_quality_note,
        "detection_count": len(report.detections),
        "pending_duplicate_count": pending_dups,
        "is_synthetic": report.is_synthetic,
        "created_at": report.created_at,
    }


def serialize_duplicate_candidate(cand: DuplicateCandidate, db: Session, upload_dir: Path) -> dict:
    other = db.get(RoadReport, cand.possible_duplicate_report_id)
    return {
        "candidate_id": cand.candidate_id,
        "report_id": cand.report_id,
        "possible_duplicate_report_id": cand.possible_duplicate_report_id,
        "geo_distance": cand.geo_distance,
        "image_similarity": cand.image_similarity,
        "text_similarity": cand.text_similarity,
        "combined_score": cand.combined_score,
        "same_hazard_type": cand.same_hazard_type,
        "review_status": cand.review_status,
        "created_at": cand.created_at,
        "candidate_description": other.description if other else None,
        "candidate_location_label": other.location_label if other else None,
        "candidate_image_url": _to_public_url(other.annotated_image_path or other.image_path, upload_dir) if other else None,
        "candidate_status": other.status if other else None,
        "candidate_severity": (other.reviewer_severity_override or other.overall_severity) if other else None,
    }


def serialize_report_detail(report: RoadReport, db: Session, upload_dir: Path) -> dict:
    data = serialize_report_summary(report, upload_dir)
    data.update({
        "image_width": report.image_width,
        "image_height": report.image_height,
        "ai_summary": report.ai_summary,
        "updated_at": report.updated_at,
        "detections": [
            {
                "detection_id": d.detection_id,
                "report_id": d.report_id,
                "hazard_type": d.hazard_type,
                "confidence": d.confidence,
                "bbox": d.bbox,
                "severity": d.severity,
                "severity_score": d.severity_score,
                "severity_factors": d.severity_factors,
                "explanation": d.explanation,
                "model_version": d.model_version,
                "created_at": d.created_at,
            }
            for d in report.detections
        ],
        "duplicate_candidates": [
            serialize_duplicate_candidate(c, db, upload_dir)
            for c in sorted(report.duplicate_candidates, key=lambda x: -x.combined_score)
        ],
        "review_actions": [
            {
                "action_id": a.action_id,
                "report_id": a.report_id,
                "reviewer_id": a.reviewer_id,
                "reviewer_name": a.reviewer_name,
                "action": a.action,
                "remarks": a.remarks,
                "created_at": a.created_at,
            }
            for a in sorted(report.review_actions, key=lambda x: x.created_at, reverse=True)
        ],
    })
    return data


def create_report_from_bytes(
    db: Session,
    settings: Settings,
    raw_bytes: bytes,
    latitude: float,
    longitude: float,
    description: Optional[str] = None,
    location_label: Optional[str] = None,
    location_context: str = "standard_road",
    user_impact: str = "moderate",
    reported_at: Optional[datetime] = None,
    auto_analyse: bool = True,
    provider: Optional[str] = None,
    is_synthetic: bool = False,
) -> RoadReport:
    validate_coordinates(latitude, longitude)
    clean_img, quality_note, meta = validate_and_sanitize_image(
        raw_bytes,
        max_mb=settings.max_upload_mb,
        max_dimension=settings.max_image_dimension,
    )
    saved_path = save_sanitized_image(clean_img, settings.resolved_upload_dir, prefix="report")
    embedding = compute_image_embedding(clean_img)

    rep_dt = reported_at or datetime.now(timezone.utc)
    if rep_dt.tzinfo is None:
        rep_dt = rep_dt.replace(tzinfo=timezone.utc)

    report = RoadReport(
        latitude=round(float(latitude), 6),
        longitude=round(float(longitude), 6),
        location_label=(location_label or "").strip() or None,
        location_context=(location_context or "standard_road").strip(),
        description=(description or "").strip() or None,
        user_impact=(user_impact or "moderate").strip().lower(),
        image_path=str(saved_path),
        image_width=meta["width"],
        image_height=meta["height"],
        image_embedding=embedding,
        reported_at=rep_dt,
        status="submitted",
        data_quality_note=quality_note or None,
        is_synthetic=is_synthetic,
    )
    db.add(report)
    db.commit()
    db.refresh(report)

    if auto_analyse:
        analyse_report(db, settings, report.report_id, provider=provider)
        db.refresh(report)

    return report


def analyse_report(
    db: Session,
    settings: Settings,
    report_id: int,
    provider: Optional[str] = None,
) -> RoadReport:
    report = db.get(RoadReport, report_id)
    if not report:
        raise LookupError(f"Report {report_id} not found.")

    img_path = Path(report.image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Stored image missing for report {report_id}.")

    image = Image.open(img_path).convert("RGB")
    report.image_width, report.image_height = image.size
    report.status = "processing"
    db.commit()

    det_result = run_hazard_detection(image, settings, provider=provider)

    # Clear prior detections before saving new run
    db.query(HazardDetection).filter(HazardDetection.report_id == report.report_id).delete()
    total_found = len(det_result.detections)

    annotated_payload: list[dict] = []
    max_sev_score = 0.0
    max_sev_level = "none"
    dominant_type: Optional[str] = None
    best_rank_key = (-1.0, -1.0)

    for raw in det_result.detections:
        sev_level, sev_score, sev_factors = compute_detection_severity(
            hazard_type=raw.hazard_type,
            bbox=raw.bbox,
            image_width=image.width,
            image_height=image.height,
            total_hazards_in_report=total_found,
            user_impact=report.user_impact,
        )
        entity = HazardDetection(
            report_id=report.report_id,
            hazard_type=raw.hazard_type,
            confidence=raw.confidence,
            bbox=raw.bbox,
            severity=sev_level,
            severity_score=sev_score,
            severity_factors=sev_factors,
            explanation=raw.explanation,
            model_version=det_result.model_version,
        )
        db.add(entity)
        annotated_payload.append({
            "hazard_type": raw.hazard_type,
            "confidence": raw.confidence,
            "bbox": raw.bbox,
            "severity": sev_level,
        })
        if sev_score >= max_sev_score:
            max_sev_score = sev_score
        if SEVERITY_RANK.get(sev_level, 0) > SEVERITY_RANK.get(max_sev_level, 0):
            max_sev_level = sev_level
        rank_key = (sev_score, raw.confidence)
        if rank_key > best_rank_key:
            best_rank_key = rank_key
            dominant_type = raw.hazard_type

    # Render annotated image preview with color-coded bounding boxes
    ann_filename = f"annotated_{img_path.stem}.jpg"
    ann_path = settings.resolved_upload_dir / ann_filename
    render_annotated_image(image, annotated_payload, ann_path)

    report.annotated_image_path = str(ann_path)
    report.overall_severity = max_sev_level
    report.severity_score = round(max_sev_score, 1)
    report.dominant_hazard_type = dominant_type
    report.analysis_mode = det_result.analysis_mode
    report.model_version = det_result.model_version
    if det_result.warning:
        existing_note = (report.data_quality_note or "").strip()
        if det_result.warning not in existing_note:
            # Keep user privacy/quality note if present without duplicating warnings
            base_note = existing_note.split(" | ")[0] if " | " in existing_note else existing_note
            report.data_quality_note = f"{base_note} | {det_result.warning}".strip(" |")
    if det_result.summary:
        report.ai_summary = det_result.summary
    report.status = "under_review"

    db.commit()
    db.refresh(report)

    # Run duplicate candidate search, recompute priority scores & hotspots
    refresh_duplicates_for_report(db, settings, report.report_id)
    recompute_all_priorities(db, settings)
    recompute_hotspots(db, settings)
    db.refresh(report)
    return report


def refresh_duplicates_for_report(db: Session, settings: Settings, report_id: int) -> list[DuplicateCandidate]:
    target = db.get(RoadReport, report_id)
    if not target:
        return []

    # Preserve already-reviewed decisions while refreshing pending candidates
    existing = db.query(DuplicateCandidate).filter(DuplicateCandidate.report_id == report_id).all()
    reviewed_map = {
        c.possible_duplicate_report_id: c.review_status
        for c in existing
        if c.review_status != "pending"
    }
    db.query(DuplicateCandidate).filter(
        DuplicateCandidate.report_id == report_id,
        DuplicateCandidate.review_status == "pending",
    ).delete()

    target_time = target.reported_at
    if target_time.tzinfo is None:
        target_time = target_time.replace(tzinfo=timezone.utc)
    window_delta = timedelta(days=settings.duplicate_time_window_days)

    others = db.query(RoadReport).filter(RoadReport.report_id != report_id).all()
    created: list[DuplicateCandidate] = []
    for other in others:
        dist = haversine_meters(target.latitude, target.longitude, other.latitude, other.longitude)
        if dist > settings.duplicate_radius_meters:
            continue

        other_time = other.reported_at
        if other_time.tzinfo is None:
            other_time = other_time.replace(tzinfo=timezone.utc)
        if abs((target_time - other_time).total_seconds()) > window_delta.total_seconds():
            continue

        img_sim = cosine_similarity(target.image_embedding, other.image_embedding)
        txt_sim = text_similarity(target.description, other.description)
        same_cls = bool(
            target.dominant_hazard_type
            and other.dominant_hazard_type
            and target.dominant_hazard_type == other.dominant_hazard_type
        )

        # Flag as candidate if image similarity is strong OR close proximity + same hazard / text match
        if not (
            img_sim >= settings.duplicate_image_threshold
            or (dist <= 60.0 and same_cls)
            or (dist <= 100.0 and txt_sim >= settings.duplicate_text_threshold)
        ):
            continue

        if other.report_id in reviewed_map:
            continue

        comb = combined_duplicate_score(
            geo_distance_m=dist,
            radius_m=settings.duplicate_radius_meters,
            image_sim=img_sim,
            text_sim=txt_sim,
            same_hazard=same_cls,
        )
        cand = DuplicateCandidate(
            report_id=target.report_id,
            possible_duplicate_report_id=other.report_id,
            geo_distance=round(dist, 1),
            image_similarity=img_sim,
            text_similarity=txt_sim,
            combined_score=comb,
            same_hazard_type=same_cls,
            review_status="pending",
        )
        db.add(cand)
        created.append(cand)

    db.commit()
    return created


def recompute_all_priorities(db: Session, settings: Settings) -> None:
    reports = db.query(RoadReport).all()
    if not reports:
        return
    now = datetime.now(timezone.utc)

    for rep in reports:
        # Count distinct nearby active reports within 200m (repeat-report signal)
        repeat_count = 0
        for other in reports:
            if other.report_id == rep.report_id or other.status == "rejected":
                continue
            dist = haversine_meters(rep.latitude, rep.longitude, other.latitude, other.longitude)
            if dist <= 200.0:
                repeat_count += 1

        effective_sev = rep.reviewer_severity_override or rep.overall_severity
        reviewer_confirmed = rep.status in ("accepted", "resolved") or bool(rep.reviewer_severity_override)

        score, breakdown = compute_priority_score(
            severity_level=effective_sev,
            severity_score=rep.severity_score,
            repeat_report_count=repeat_count,
            reported_at=rep.reported_at,
            location_context=rep.location_context,
            reviewer_confirmed=reviewer_confirmed,
            now=now,
        )
        rep.priority_score = score
        rep.priority_breakdown = breakdown

    db.commit()


def recompute_hotspots(db: Session, settings: Settings) -> list[RoadHotspot]:
    reports = db.query(RoadReport).all()
    payload = [
        {
            "report_id": r.report_id,
            "latitude": r.latitude,
            "longitude": r.longitude,
            "dominant_hazard_type": r.dominant_hazard_type,
            "overall_severity": r.reviewer_severity_override or r.overall_severity,
            "priority_score": r.priority_score,
            "status": r.status,
        }
        for r in reports
    ]
    clusters = cluster_hotspots(
        payload,
        radius_meters=settings.hotspot_radius_meters,
        min_reports=settings.hotspot_min_reports,
    )

    db.query(RoadHotspot).delete()
    saved: list[RoadHotspot] = []
    for c in clusters:
        hs = RoadHotspot(**c)
        db.add(hs)
        saved.append(hs)
    db.commit()
    return saved


def record_review_action(
    db: Session,
    settings: Settings,
    report_id: int,
    action: str,
    reviewer_name: str,
    remarks: Optional[str] = None,
    severity_override: Optional[str] = None,
) -> RoadReport:
    report = db.get(RoadReport, report_id)
    if not report:
        raise LookupError(f"Report {report_id} not found.")

    if action == "accept":
        report.status = "accepted"
    elif action == "reject":
        report.status = "rejected"
    elif action == "resolve":
        report.status = "resolved"
    elif action == "under_review":
        report.status = "under_review"
    elif action == "severity_override" and severity_override:
        report.reviewer_severity_override = severity_override

    if severity_override:
        report.reviewer_severity_override = severity_override

    db.add(
        ReviewAction(
            report_id=report.report_id,
            reviewer_name=reviewer_name.strip() or "Admin Reviewer",
            action=action,
            remarks=(remarks or "").strip() or None,
        )
    )
    db.commit()
    recompute_all_priorities(db, settings)
    recompute_hotspots(db, settings)
    db.refresh(report)
    return report


def generate_and_save_brief(db: Session, settings: Settings, report_id: int) -> tuple[str, str]:
    report = db.get(RoadReport, report_id)
    if not report:
        raise LookupError(f"Report {report_id} not found.")

    pending_dups = sum(1 for d in report.duplicate_candidates if d.review_status == "pending")
    ctx = {
        "report_id": report.report_id,
        "latitude": report.latitude,
        "longitude": report.longitude,
        "location_label": report.location_label,
        "location_context": report.location_context,
        "status": report.status,
        "overall_severity": report.reviewer_severity_override or report.overall_severity,
        "severity_score": report.severity_score,
        "priority_score": report.priority_score,
        "description": report.description,
        "user_impact": report.user_impact,
        "pending_duplicates": pending_dups,
        "is_synthetic": report.is_synthetic,
        "detections": [
            {
                "hazard_type": d.hazard_type,
                "severity": d.severity,
                "confidence": d.confidence,
            }
            for d in report.detections
        ],
    }
    brief, source = generate_maintenance_brief(ctx, settings)
    report.ai_summary = brief
    db.commit()
    return brief, source
