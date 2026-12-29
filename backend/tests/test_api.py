from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw


def _make_sample_pothole_bytes() -> bytes:
    img = Image.new("RGB", (480, 320), color=(118, 120, 124))
    draw = ImageDraw.Draw(img)
    draw.ellipse([180, 175, 310, 260], fill=(22, 22, 24), outline=(170, 165, 155), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestRoadGuardAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        tmp_path = Path(cls.tmpdir.name)
        os.environ["DATABASE_URL"] = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
        os.environ["UPLOAD_DIR"] = str(tmp_path / "uploads")
        os.environ["AUTO_SEED_DEMO_DATA"] = "false"
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["DETECTOR_PROVIDER"] = "baseline"
        os.environ["DISABLE_SQLALCHEMY_CEXT"] = "1"

        # Reset cached settings and rebuild DB engine for isolated test run
        from app.core import config, database
        config.get_settings.cache_clear()
        test_settings = config.get_settings()
        database.engine = database._make_engine(test_settings.database_url)
        database.SessionLocal.configure(bind=database.engine)
        database.init_db()

        from app.main import create_app
        cls.app = create_app()
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        from app.core import database
        database.engine.dispose()
        cls.tmpdir.cleanup()

    def test_end_to_end_report_lifecycle(self):
        # 1. Health & config
        h = self.client.get("/api/v1/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        c = self.client.get("/api/v1/config")
        self.assertEqual(c.status_code, 200)
        self.assertIn("pothole", c.json()["supported_hazard_types"])

        # 2. Submit report 1
        img_bytes = _make_sample_pothole_bytes()
        r1 = self.client.post(
            "/api/v1/reports",
            files={"image": ("pothole1.png", img_bytes, "image/png")},
            data={
                "latitude": "28.6315",
                "longitude": "77.2167",
                "location_label": "Test Junction A",
                "location_context": "intersection_crossing",
                "user_impact": "severe",
                "description": "Wide pothole in center lane",
                "provider": "baseline",
            },
        )
        self.assertEqual(r1.status_code, 201, r1.text)
        rep1 = r1.json()
        self.assertEqual(rep1["status"], "under_review")
        self.assertEqual(rep1["analysis_mode"], "local_cv_baseline")
        self.assertIsNotNone(rep1["annotated_image_url"])
        rep1_id = rep1["report_id"]

        # 3. Submit nearby near-duplicate report 2
        r2 = self.client.post(
            "/api/v1/reports",
            files={"image": ("pothole2.png", img_bytes, "image/png")},
            data={
                "latitude": "28.6316",
                "longitude": "77.2168",
                "location_label": "Test Junction A East",
                "location_context": "intersection_crossing",
                "user_impact": "severe",
                "description": "Wide pothole center lane junction",
                "provider": "baseline",
            },
        )
        self.assertEqual(r2.status_code, 201, r2.text)
        rep2_id = r2.json()["report_id"]

        # 4. Duplicate candidate should be flagged
        dups = self.client.get(f"/api/v1/reports/{rep2_id}/duplicates")
        self.assertEqual(dups.status_code, 200)
        dup_list = dups.json()
        self.assertGreaterEqual(len(dup_list), 1)
        cand_id = dup_list[0]["candidate_id"]

        # 5. Review duplicate candidate
        rev_dup = self.client.post(
            f"/api/v1/duplicates/{cand_id}/review",
            json={"review_status": "confirmed_duplicate"},
        )
        self.assertEqual(rev_dup.status_code, 200)
        self.assertEqual(rev_dup.json()["review_status"], "confirmed_duplicate")

        # 6. Hotspots should group the two nearby reports
        hs = self.client.get("/api/v1/hotspots?refresh=true")
        self.assertEqual(hs.status_code, 200)
        self.assertGreaterEqual(len(hs.json()), 1)

        # 7. Reviewer accepts report & overrides severity
        rev = self.client.post(
            f"/api/v1/reports/{rep1_id}/review",
            json={
                "action": "accept",
                "reviewer_name": "QA Engineer",
                "remarks": "Confirmed deep cavity.",
                "severity_override": "high",
            },
        )
        self.assertEqual(rev.status_code, 200)
        self.assertEqual(rev.json()["status"], "accepted")
        self.assertEqual(rev.json()["overall_severity"], "high")
        self.assertGreaterEqual(len(rev.json()["review_actions"]), 1)

        # 8. Deterministic brief generation (no key needed)
        brief = self.client.post(f"/api/v1/reports/{rep1_id}/summary")
        self.assertEqual(brief.status_code, 200)
        self.assertIn("priority score", brief.json()["summary"].lower())

        # 9. Analytics & priority queue & map reports
        self.assertEqual(self.client.get("/api/v1/analytics/summary").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/priority-queue").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/map/reports").status_code, 200)

        # 10. Reject invalid upload
        bad = self.client.post(
            "/api/v1/reports",
            files={"image": ("bad.txt", b"hello world", "text/plain")},
            data={"latitude": "28.63", "longitude": "77.21"},
        )
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
