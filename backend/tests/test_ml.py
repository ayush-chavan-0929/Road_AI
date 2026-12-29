from __future__ import annotations

import io
import unittest
from datetime import datetime, timedelta, timezone

from PIL import Image

from app.ml.detector import LocalCVBaselineDetector, _normalize_box_2d_to_pixels
from app.ml.embeddings import combined_duplicate_score, compute_image_embedding, cosine_similarity, text_similarity
from app.ml.hotspots import cluster_hotspots
from app.ml.image_utils import ImageValidationError, validate_and_sanitize_image
from app.ml.prioritizer import compute_priority_score
from app.ml.severity import compute_detection_severity
from app.utils.geo import haversine_meters, validate_coordinates


class TestMLPipeline(unittest.TestCase):
    def test_geo_distance_and_validation(self):
        validate_coordinates(28.6315, 77.2167)
        with self.assertRaises(ValueError):
            validate_coordinates(95.0, 0.0)
        d = haversine_meters(28.6315, 77.2167, 28.6317, 77.2170)
        self.assertGreater(d, 20.0)
        self.assertLess(d, 60.0)

    def test_image_validation_and_sanitization(self):
        img = Image.new("RGB", (320, 240), color=(110, 110, 115))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        clean, _note, meta = validate_and_sanitize_image(buf.getvalue(), max_mb=5)
        self.assertEqual(clean.size, (320, 240))
        self.assertEqual(meta["original_format"], "PNG")

        with self.assertRaises(ImageValidationError):
            validate_and_sanitize_image(b"not an image")

    def test_severity_independent_of_confidence(self):
        lvl1, score1, factors = compute_detection_severity(
            hazard_type="pothole",
            bbox=[200, 250, 500, 420],
            image_width=800,
            image_height=520,
            total_hazards_in_report=2,
            user_impact="severe",
        )
        self.assertIn(lvl1, ("medium", "high"))
        self.assertGreater(score1, 50.0)
        self.assertIn("independent", factors["note"].lower())

        # Smaller shoulder crack with low impact should score lower
        lvl2, score2, _ = compute_detection_severity(
            hazard_type="longitudinal_crack",
            bbox=[20, 160, 80, 200],
            image_width=800,
            image_height=520,
            total_hazards_in_report=1,
            user_impact="minor",
        )
        self.assertLess(score2, score1)
        self.assertEqual(lvl2, "low")

    def test_embeddings_and_duplicate_scoring(self):
        img_a = Image.new("RGB", (200, 200), color=(80, 80, 85))
        img_b = Image.new("RGB", (200, 200), color=(82, 81, 86))
        emb_a = compute_image_embedding(img_a)
        emb_b = compute_image_embedding(img_b)
        sim = cosine_similarity(emb_a, emb_b)
        self.assertGreater(sim, 0.90)

        ts = text_similarity("Deep pothole near metro gate", "Large pothole near metro gate crossing")
        self.assertGreater(ts, 0.4)

        comb = combined_duplicate_score(25.0, 150.0, sim, ts, same_hazard=True)
        self.assertGreater(comb, 0.7)

    def test_priority_scoring(self):
        now = datetime.now(timezone.utc)
        high_score, brk = compute_priority_score(
            severity_level="high",
            severity_score=85.0,
            repeat_report_count=4,
            reported_at=now - timedelta(hours=6),
            location_context="school_hospital_zone",
            reviewer_confirmed=True,
            now=now,
        )
        low_score, _ = compute_priority_score(
            severity_level="low",
            severity_score=25.0,
            repeat_report_count=0,
            reported_at=now - timedelta(days=35),
            location_context="low_traffic_lane",
            reviewer_confirmed=False,
            now=now,
        )
        self.assertGreater(high_score, low_score + 40.0)
        self.assertIn("severity_contribution", brk)

    def test_hotspot_clustering(self):
        reports = [
            {"report_id": 1, "latitude": 28.6315, "longitude": 77.2167, "dominant_hazard_type": "pothole", "overall_severity": "high", "priority_score": 82, "status": "accepted"},
            {"report_id": 2, "latitude": 28.6317, "longitude": 77.2169, "dominant_hazard_type": "pothole", "overall_severity": "high", "priority_score": 78, "status": "under_review"},
            {"report_id": 3, "latitude": 28.6500, "longitude": 77.2400, "dominant_hazard_type": "debris", "overall_severity": "low", "priority_score": 30, "status": "under_review"},
        ]
        clusters = cluster_hotspots(reports, radius_meters=250.0, min_reports=2)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["hazard_count"], 2)
        self.assertEqual(clusters[0]["geometry"]["type"], "Polygon")

    def test_box_normalization(self):
        bbox = _normalize_box_2d_to_pixels([100, 200, 500, 700], width=1000, height=500)
        self.assertEqual(bbox, [200, 50, 700, 250])

    def test_baseline_detector_smoke(self):
        img = Image.new("RGB", (400, 300), color=(115, 115, 120))
        res = LocalCVBaselineDetector().detect(img)
        self.assertEqual(res.analysis_mode, "local_cv_baseline")


if __name__ == "__main__":
    unittest.main()
