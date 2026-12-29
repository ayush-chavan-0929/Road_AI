from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import REPORT_STATUSES, SEVERITY_LEVELS, SUPPORTED_HAZARD_TYPES
from app.core.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True, index=True)
    role: Mapped[str] = mapped_column(String(32), default="reporter", nullable=False)  # reporter | reviewer | admin
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    reports: Mapped[list["RoadReport"]] = relationship(back_populates="reporter")
    review_actions: Mapped[list["ReviewAction"]] = relationship(back_populates="reviewer")


class RoadReport(Base):
    __tablename__ = "road_reports"

    report_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    longitude: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    location_label: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    location_context: Mapped[str] = mapped_column(String(64), default="standard_road", nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_impact: Mapped[str] = mapped_column(String(32), default="moderate", nullable=False)  # none | minor | moderate | severe

    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    annotated_image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    image_width: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    image_embedding: Mapped[Optional[list[float]]] = mapped_column(JSON, nullable=True)

    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="submitted", nullable=False, index=True)

    # Derived summary fields (computed from detections + rules + reviewer overrides)
    overall_severity: Mapped[str] = mapped_column(String(16), default="none", nullable=False, index=True)
    severity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    reviewer_severity_override: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    dominant_hazard_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    priority_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False, index=True)
    priority_breakdown: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    analysis_mode: Mapped[str] = mapped_column(String(64), default="pending", nullable=False)
    model_version: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    data_quality_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ai_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    reporter: Mapped[Optional["User"]] = relationship(back_populates="reports")
    detections: Mapped[list["HazardDetection"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )
    duplicate_candidates: Mapped[list["DuplicateCandidate"]] = relationship(
        back_populates="report",
        foreign_keys="DuplicateCandidate.report_id",
        cascade="all, delete-orphan",
    )
    review_actions: Mapped[list["ReviewAction"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )


class HazardDetection(Base):
    __tablename__ = "hazard_detections"

    detection_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("road_reports.report_id", ondelete="CASCADE"), nullable=False, index=True)
    hazard_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)  # Model certainty only, NOT physical danger
    bbox: Mapped[list[int]] = mapped_column(JSON, nullable=False)  # [x1, y1, x2, y2] in pixels
    severity: Mapped[str] = mapped_column(String(16), nullable=False)  # low | medium | high
    severity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    severity_factors: Mapped[dict] = mapped_column(JSON, nullable=False)
    explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_version: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    report: Mapped["RoadReport"] = relationship(back_populates="detections")


class DuplicateCandidate(Base):
    __tablename__ = "duplicate_candidates"

    candidate_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("road_reports.report_id", ondelete="CASCADE"), nullable=False, index=True)
    possible_duplicate_report_id: Mapped[int] = mapped_column(
        ForeignKey("road_reports.report_id", ondelete="CASCADE"), nullable=False, index=True
    )
    geo_distance: Mapped[float] = mapped_column(Float, nullable=False)  # meters
    image_similarity: Mapped[float] = mapped_column(Float, nullable=False)  # 0..1 cosine similarity
    text_similarity: Mapped[float] = mapped_column(Float, nullable=False)  # 0..1 token similarity
    combined_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    same_hazard_type: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    review_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)  # pending | confirmed_duplicate | not_duplicate
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    report: Mapped["RoadReport"] = relationship(back_populates="duplicate_candidates", foreign_keys=[report_id])
    possible_duplicate_report: Mapped["RoadReport"] = relationship(foreign_keys=[possible_duplicate_report_id])


class RoadHotspot(Base):
    __tablename__ = "road_hotspots"

    hotspot_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cluster_key: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    center_lat: Mapped[float] = mapped_column(Float, nullable=False)
    center_lon: Mapped[float] = mapped_column(Float, nullable=False)
    radius_meters: Mapped[float] = mapped_column(Float, nullable=False)
    geometry: Mapped[dict] = mapped_column(JSON, nullable=False)  # GeoJSON Point/Polygon
    hazard_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    report_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False)
    dominant_hazard_type: Mapped[str] = mapped_column(String(64), nullable=False)
    max_severity: Mapped[str] = mapped_column(String(16), default="low", nullable=False)
    priority_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_updated: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ReviewAction(Base):
    __tablename__ = "review_actions"

    action_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("road_reports.report_id", ondelete="CASCADE"), nullable=False, index=True)
    reviewer_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True)
    reviewer_name: Mapped[str] = mapped_column(String(120), default="Admin Reviewer", nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)  # accept | reject | resolve | under_review | severity_override
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    report: Mapped["RoadReport"] = relationship(back_populates="review_actions")
    reviewer: Mapped[Optional["User"]] = relationship(back_populates="review_actions")
