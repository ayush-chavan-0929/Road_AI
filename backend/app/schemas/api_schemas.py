from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    detection_id: int
    report_id: int
    hazard_type: str
    confidence: float
    bbox: list[int]
    severity: str
    severity_score: float
    severity_factors: dict[str, Any]
    explanation: Optional[str] = None
    model_version: str
    created_at: datetime


class DuplicateCandidateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    candidate_id: int
    report_id: int
    possible_duplicate_report_id: int
    geo_distance: float
    image_similarity: float
    text_similarity: float
    combined_score: float
    same_hazard_type: bool
    review_status: str
    created_at: datetime
    candidate_description: Optional[str] = None
    candidate_location_label: Optional[str] = None
    candidate_image_url: Optional[str] = None
    candidate_status: Optional[str] = None
    candidate_severity: Optional[str] = None


class ReviewActionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    action_id: int
    report_id: int
    reviewer_id: Optional[int] = None
    reviewer_name: str
    action: str
    remarks: Optional[str] = None
    created_at: datetime


class ReportSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    report_id: int
    latitude: float
    longitude: float
    location_label: Optional[str] = None
    location_context: str
    description: Optional[str] = None
    user_impact: str
    image_url: str
    annotated_image_url: Optional[str] = None
    reported_at: datetime
    status: str
    overall_severity: str
    severity_score: float
    reviewer_severity_override: Optional[str] = None
    dominant_hazard_type: Optional[str] = None
    priority_score: float
    priority_breakdown: Optional[dict[str, Any]] = None
    analysis_mode: str
    model_version: Optional[str] = None
    data_quality_note: Optional[str] = None
    detection_count: int = 0
    pending_duplicate_count: int = 0
    is_synthetic: bool = False
    created_at: datetime


class ReportDetailOut(ReportSummaryOut):
    image_width: int
    image_height: int
    ai_summary: Optional[str] = None
    updated_at: datetime
    detections: list[DetectionOut] = []
    duplicate_candidates: list[DuplicateCandidateOut] = []
    review_actions: list[ReviewActionOut] = []


class MapReportOut(BaseModel):
    report_id: int
    latitude: float
    longitude: float
    location_label: Optional[str] = None
    dominant_hazard_type: Optional[str] = None
    overall_severity: str
    priority_score: float
    status: str
    detection_count: int
    image_url: str
    annotated_image_url: Optional[str] = None
    reported_at: datetime
    is_synthetic: bool


class HotspotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    hotspot_id: int
    cluster_key: str
    center_lat: float
    center_lon: float
    radius_meters: float
    geometry: dict[str, Any]
    hazard_count: int
    report_ids: list[int]
    dominant_hazard_type: str
    max_severity: str
    priority_score: float
    last_updated: datetime


class AnalyseRequest(BaseModel):
    provider: str = Field(default="auto", pattern="^(auto|gemini|baseline)$")


class ReviewRequest(BaseModel):
    action: str = Field(..., pattern="^(accept|reject|resolve|under_review|severity_override)$")
    reviewer_name: str = Field(default="Admin Reviewer", min_length=1, max_length=120)
    remarks: Optional[str] = Field(default=None, max_length=1000)
    severity_override: Optional[str] = Field(default=None, pattern="^(low|medium|high|none)$")


class StatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(submitted|processing|under_review|accepted|rejected|resolved)$")
    reviewer_name: str = Field(default="Admin Reviewer", min_length=1, max_length=120)
    remarks: Optional[str] = Field(default=None, max_length=1000)


class DuplicateReviewRequest(BaseModel):
    review_status: str = Field(..., pattern="^(pending|confirmed_duplicate|not_duplicate)$")


class AnalyticsSummaryOut(BaseModel):
    total_reports: int
    synthetic_reports: int
    real_reports: int
    total_detections: int
    active_hotspots: int
    pending_duplicates: int
    high_priority_count: int
    by_status: dict[str, int]
    by_severity: dict[str, int]
    by_hazard_type: dict[str, int]
    by_analysis_mode: dict[str, int]
    avg_priority_score: float
