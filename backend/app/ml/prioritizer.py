from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Optional


# Documented placeholder weights from the RoadGuard AI project plan.
# Tune using reviewer labels / ground truth once collected.
PRIORITY_WEIGHTS = {
    "severity": 0.40,
    "repeat_reports": 0.25,
    "recency": 0.20,
    "location_context": 0.15,
}

LOCATION_CONTEXT_SCORES = {
    "school_hospital_zone": 1.00,
    "highway_arterial": 0.85,
    "intersection_crossing": 0.80,
    "market_transit_hub": 0.78,
    "standard_road": 0.50,
    "low_traffic_lane": 0.25,
}

SEVERITY_LEVEL_BASE = {
    "high": 85.0,
    "medium": 55.0,
    "low": 28.0,
    "none": 5.0,
}


def compute_priority_score(
    severity_level: str,
    severity_score: float,
    repeat_report_count: int,
    reported_at: datetime,
    location_context: str = "standard_road",
    reviewer_confirmed: bool = False,
    now: Optional[datetime] = None,
) -> tuple[float, dict[str, Any]]:
    """
    Explainable maintenance-priority score (0..100).
    Explicitly NOT a calibrated accident probability.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    if reported_at.tzinfo is None:
        reported_at = reported_at.replace(tzinfo=timezone.utc)

    # 1. Severity component (0..1)
    effective_sev = severity_score if severity_score > 0 else SEVERITY_LEVEL_BASE.get(severity_level, 5.0)
    if reviewer_confirmed and severity_level in ("high", "medium", "low"):
        # Small boost when a human reviewer has confirmed the severity
        effective_sev = min(100.0, max(effective_sev, SEVERITY_LEVEL_BASE[severity_level]) + 5.0)
    sev_norm = min(1.0, max(0.0, effective_sev / 100.0))

    # 2. Repeat-report component (0..1) - diminishing returns via log curve
    repeat_norm = min(1.0, math.log1p(max(0, repeat_report_count)) / math.log1p(6))

    # 3. Recency component (0..1) - exponential decay (half-life ~14 days)
    age_days = max(0.0, (now - reported_at).total_seconds() / 86400.0)
    recency_norm = math.exp(-age_days / 20.0)

    # 4. Location-context component (0..1)
    context_norm = LOCATION_CONTEXT_SCORES.get(location_context or "standard_road", 0.50)

    weighted = (
        PRIORITY_WEIGHTS["severity"] * sev_norm
        + PRIORITY_WEIGHTS["repeat_reports"] * repeat_norm
        + PRIORITY_WEIGHTS["recency"] * recency_norm
        + PRIORITY_WEIGHTS["location_context"] * context_norm
    )
    score = round(min(100.0, max(0.0, weighted * 100.0)), 1)

    breakdown = {
        "severity_component": round(sev_norm * 100, 1),
        "severity_contribution": round(PRIORITY_WEIGHTS["severity"] * sev_norm * 100, 1),
        "repeat_reports_component": round(repeat_norm * 100, 1),
        "repeat_reports_contribution": round(PRIORITY_WEIGHTS["repeat_reports"] * repeat_norm * 100, 1),
        "repeat_report_count": repeat_report_count,
        "recency_component": round(recency_norm * 100, 1),
        "recency_contribution": round(PRIORITY_WEIGHTS["recency"] * recency_norm * 100, 1),
        "age_days": round(age_days, 1),
        "location_context_key": location_context,
        "location_context_component": round(context_norm * 100, 1),
        "location_context_contribution": round(PRIORITY_WEIGHTS["location_context"] * context_norm * 100, 1),
        "reviewer_confirmed": reviewer_confirmed,
        "weights": PRIORITY_WEIGHTS,
        "disclaimer": "Explainable maintenance-prioritisation score, not a calibrated accident probability.",
    }
    return score, breakdown
