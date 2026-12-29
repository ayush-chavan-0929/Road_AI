from __future__ import annotations

SUPPORTED_HAZARD_TYPES = [
    "pothole",
    "damaged_surface",
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "open_manhole",
    "waterlogging",
    "debris",
]

REPORT_STATUSES = [
    "submitted",
    "processing",
    "under_review",
    "accepted",
    "rejected",
    "resolved",
]

SEVERITY_LEVELS = ["low", "medium", "high", "none"]
