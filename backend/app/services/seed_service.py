from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, Settings
from app.models.entities import RoadReport
from app.services.report_service import create_report_from_bytes, record_review_action

logger = logging.getLogger(__name__)


def _ensure_synthetic_samples(sample_dir: Path) -> None:
    if len(list(sample_dir.glob("sample_*.png"))) >= 6:
        return
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from generate_sample_images import generate_all_samples
    generate_all_samples(sample_dir)


def seed_demo_data(db: Session, settings: Settings, force: bool = False) -> int:
    """
    Seed clearly labeled synthetic demo road reports across a realistic city grid
    (Connaught Place / Central Delhi demo coordinates) so maps, hotspots, duplicate
    candidates, and priority rankings work immediately on first launch.
    """
    existing_count = db.query(RoadReport).count()
    if existing_count > 0 and not force:
        return 0

    sample_dir = settings.resolved_sample_dir
    _ensure_synthetic_samples(sample_dir)

    now = datetime.now(timezone.utc)

    # All entries explicitly marked is_synthetic=True
    demo_specs = [
        {
            "file": "sample_pothole_large.png",
            "lat": 28.6315,
            "lon": 77.2167,
            "label": "Outer Circle Rd near Block B",
            "context": "intersection_crossing",
            "impact": "severe",
            "desc": "Deep wide pothole in main driving lane causing vehicles to swerve sharply.",
            "days_ago": 0.6,
            "review": ("accept", "High-priority visual inspection scheduled."),
        },
        {
            "file": "sample_pothole_dup.png",
            "lat": 28.6317,
            "lon": 77.2170,
            "label": "Outer Circle Rd (east side, Block B)",
            "context": "intersection_crossing",
            "impact": "severe",
            "desc": "Large pothole blocking lane near Block B crossing, cars swerving.",
            "days_ago": 0.2,
            "review": None,
        },
        {
            "file": "sample_open_manhole.png",
            "lat": 28.6312,
            "lon": 77.2163,
            "label": "Service Lane, Block A Entry",
            "context": "school_hospital_zone",
            "impact": "severe",
            "desc": "Uncovered circular manhole cavity near pedestrian crossing and clinic gate.",
            "days_ago": 1.1,
            "review": None,
        },
        {
            "file": "sample_waterlogging.png",
            "lat": 28.6285,
            "lon": 77.2195,
            "label": "Barakhamba Underpass Approach",
            "context": "highway_arterial",
            "impact": "moderate",
            "desc": "Standing rainwater covering right lane after evening shower; poor visibility of road depth.",
            "days_ago": 2.4,
            "review": None,
        },
        {
            "file": "sample_alligator_crack.png",
            "lat": 28.6288,
            "lon": 77.2199,
            "label": "Barakhamba Rd East Carriageway",
            "context": "highway_arterial",
            "impact": "moderate",
            "desc": "Network of interconnected surface cracks spreading across outer asphalt strip.",
            "days_ago": 4.2,
            "review": ("under_review", "Added to asphalt resurfacing survey batch."),
        },
        {
            "file": "sample_pothole_dusk.png",
            "lat": 28.6352,
            "lon": 77.2242,
            "label": "Minto Road Bus Stop",
            "context": "market_transit_hub",
            "impact": "moderate",
            "desc": "Pothole photographed at dusk near bus bay; low-light image quality warning expected.",
            "days_ago": 6.5,
            "review": None,
        },
        {
            "file": "sample_debris.png",
            "lat": 28.6348,
            "lon": 77.2238,
            "label": "Minto Road Flyover Ramp",
            "context": "market_transit_hub",
            "impact": "minor",
            "desc": "Scattered loose gravel and construction rubble along shoulder lane.",
            "days_ago": 9.0,
            "review": None,
        },
        {
            "file": "sample_clean_road.png",
            "lat": 28.6258,
            "lon": 77.2102,
            "label": "Janpath South Promenade",
            "context": "low_traffic_lane",
            "impact": "none",
            "desc": "Control sample: intact asphalt surface with no visible hazard.",
            "days_ago": 11.5,
            "review": ("resolve", "Verified no actionable hazard present."),
        },
    ]

    created = 0
    for spec in demo_specs:
        img_path = sample_dir / spec["file"]
        if not img_path.exists():
            continue
        raw = img_path.read_bytes()
        rep = create_report_from_bytes(
            db=db,
            settings=settings,
            raw_bytes=raw,
            latitude=spec["lat"],
            longitude=spec["lon"],
            description=f"[SYNTHETIC DEMO] {spec['desc']}",
            location_label=spec["label"],
            location_context=spec["context"],
            user_impact=spec["impact"],
            reported_at=now - timedelta(days=spec["days_ago"]),
            auto_analyse=True,
            provider="baseline",  # Fast, deterministic, zero API quota cost on startup
            is_synthetic=True,
        )
        if spec["review"]:
            act, remark = spec["review"]
            record_review_action(
                db=db,
                settings=settings,
                report_id=rep.report_id,
                action=act,
                reviewer_name="Demo Seed Reviewer",
                remarks=remark,
            )
        created += 1

    logger.info("Seeded %d synthetic demo road reports.", created)
    return created
