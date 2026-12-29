from __future__ import annotations

from typing import Any

from app.utils.geo import bbox_area_ratio


# Keep hazard severity strictly decoupled from detector confidence.
# Confidence = how sure the model is that it saw a hazard.
# Severity = estimated physical maintenance urgency based on observable rubric factors.
CATEGORY_WEIGHT = {
    "open_manhole": 1.00,
    "pothole": 0.78,
    "alligator_crack": 0.72,
    "waterlogging": 0.68,
    "debris": 0.65,
    "damaged_surface": 0.60,
    "transverse_crack": 0.45,
    "longitudinal_crack": 0.40,
}

USER_IMPACT_SCORE = {
    "none": 0.05,
    "minor": 0.30,
    "moderate": 0.60,
    "severe": 0.95,
}

RUBRIC_WEIGHTS = {
    "relative_size": 0.35,
    "road_position": 0.15,
    "category_risk": 0.25,
    "hazard_count": 0.10,
    "user_impact": 0.15,
}


def compute_detection_severity(
    hazard_type: str,
    bbox: list[int],
    image_width: int,
    image_height: int,
    total_hazards_in_report: int = 1,
    user_impact: str = "moderate",
) -> tuple[str, float, dict[str, Any]]:
    """
    Calculate an explainable severity score (0..100) and level (low|medium|high).
    Does NOT use model confidence as a severity input.
    """
    area = bbox_area_ratio(bbox, image_width, image_height)
    # Normalize visual size: >=22% of frame saturates size component
    size_norm = min(1.0, area / 0.22)

    # Road position heuristic: hazards in the lower-middle driving lane region matter more
    if len(bbox) == 4 and image_width > 0 and image_height > 0:
        cx = ((bbox[0] + bbox[2]) / 2.0) / float(image_width)
        cy = ((bbox[1] + bbox[3]) / 2.0) / float(image_height)
    else:
        cx, cy = 0.5, 0.5

    # Horizontal centrality (0.2..0.8 is prime travel corridor)
    center_bonus = max(0.0, 1.0 - abs(cx - 0.5) * 1.8)
    # Lower frame (cy >= 0.45) typically represents closer road surface
    vertical_bonus = min(1.0, max(0.2, (cy - 0.15) / 0.70))
    position_norm = round(0.55 * center_bonus + 0.45 * vertical_bonus, 3)

    category_norm = CATEGORY_WEIGHT.get(hazard_type, 0.55)
    count_norm = min(1.0, max(0, total_hazards_in_report - 1) / 4.0 + (0.25 if total_hazards_in_report >= 1 else 0.0))
    impact_norm = USER_IMPACT_SCORE.get((user_impact or "moderate").lower(), 0.60)

    raw_score = (
        RUBRIC_WEIGHTS["relative_size"] * size_norm
        + RUBRIC_WEIGHTS["road_position"] * position_norm
        + RUBRIC_WEIGHTS["category_risk"] * category_norm
        + RUBRIC_WEIGHTS["hazard_count"] * count_norm
        + RUBRIC_WEIGHTS["user_impact"] * impact_norm
    )
    score_100 = round(min(100.0, max(0.0, raw_score * 100.0)), 1)

    if score_100 >= 66.0:
        level = "high"
    elif score_100 >= 40.0:
        level = "medium"
    else:
        level = "low"

    factors = {
        "relative_bbox_area": round(area, 4),
        "size_component": round(size_norm * 100, 1),
        "position_component": round(position_norm * 100, 1),
        "category_component": round(category_norm * 100, 1),
        "hazard_count_component": round(count_norm * 100, 1),
        "user_impact_component": round(impact_norm * 100, 1),
        "weights": RUBRIC_WEIGHTS,
        "note": "Severity is independent of detector confidence.",
    }
    return level, score_100, factors
