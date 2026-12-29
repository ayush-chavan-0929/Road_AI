from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.ml.image_utils import image_to_jpeg_bytes
from app.core.constants import SUPPORTED_HAZARD_TYPES

logger = logging.getLogger(__name__)


@dataclass
class RawDetection:
    hazard_type: str
    confidence: float
    bbox: list[int]  # [x1, y1, x2, y2] in pixel coordinates
    explanation: str = ""


@dataclass
class DetectionResult:
    detections: list[RawDetection] = field(default_factory=list)
    analysis_mode: str = "local_cv_baseline"
    model_version: str = "local-cv-baseline-v1.0"
    summary: str = ""
    warning: Optional[str] = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


GEMINI_DETECTION_PROMPT = f"""You are an expert road-infrastructure inspection assistant for RoadGuard AI.
Analyze this road photograph carefully and identify ONLY genuine, visible road hazards belonging to these supported classes:
{", ".join(SUPPORTED_HAZARD_TYPES)}

Return ONLY valid JSON matching this exact schema (no markdown fences, no extra prose):
{{
  "detections": [
    {{
      "hazard_type": "one of the supported classes above",
      "confidence": 0.0 to 1.0 (model certainty ONLY, NOT physical danger/severity),
      "box_2d": [ymin, xmin, ymax, xmax] (integers normalized 0 to 1000),
      "explanation": "brief evidence-based visual reason for flagging this region"
    }}
  ],
  "scene_summary": "1-2 concise objective sentences describing road surface condition and visibility caveats.",
  "is_road_scene": true
}}

Rules:
- If no clear road hazards are visible, return an empty detections array [].
- Keep bounding boxes tight around each distinct hazard.
- Do not guess hazards that are occluded or outside the supported class list.
- Do not claim accident probability or absolute certainty; report objective visual cues only.
- If the photo is NOT a road surface, set "is_road_scene": false and return empty detections [].
"""


def _parse_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from Gemini output text."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _normalize_box_2d_to_pixels(
    box_2d: list[Any], width: int, height: int
) -> Optional[list[int]]:
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
    except (TypeError, ValueError):
        return None

    # Scale 0..1000 normalized box into pixel [x1, y1, x2, y2]
    x1 = int(max(0, min(width - 1, round(xmin / 1000.0 * width))))
    y1 = int(max(0, min(height - 1, round(ymin / 1000.0 * height))))
    x2 = int(max(x1 + 1, min(width, round(xmax / 1000.0 * width))))
    y2 = int(max(y1 + 1, min(height, round(ymax / 1000.0 * height))))
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    return [x1, y1, x2, y2]


class GeminiHazardDetector:
    """
    Multimodal road-hazard detector backed by Google Gemini (Google AI Studio / MakerSuite free tier)
    using the official `google-genai` SDK.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    def detect(self, image: Image.Image) -> DetectionResult:
        if not self.settings.gemini_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key.strip())
        jpeg_bytes = image_to_jpeg_bytes(image, max_side=1024, quality=85)
        img_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")

        last_err: Optional[Exception] = None
        for model_name in self.settings.gemini_model_chain:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[GEMINI_DETECTION_PROMPT, img_part],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                raw_text = response.text or ""
                parsed = _parse_json_object(raw_text)

                detections: list[RawDetection] = []
                for item in parsed.get("detections", []) or []:
                    cls_name = str(item.get("hazard_type", "")).strip().lower()
                    if cls_name not in SUPPORTED_HAZARD_TYPES:
                        continue
                    bbox = _normalize_box_2d_to_pixels(
                        item.get("box_2d", []), image.width, image.height
                    )
                    if not bbox:
                        continue
                    conf = float(item.get("confidence", 0.5))
                    conf = round(max(0.05, min(0.99, conf)), 3)
                    expl = str(item.get("explanation", "")).strip()[:400]
                    detections.append(
                        RawDetection(
                            hazard_type=cls_name,
                            confidence=conf,
                            bbox=bbox,
                            explanation=expl or f"Visual region consistent with {cls_name.replace('_', ' ')}.",
                        )
                    )

                is_road = bool(parsed.get("is_road_scene", True))
                summary = str(parsed.get("scene_summary", "")).strip()[:500]
                warning = None
                if not is_road:
                    warning = "Model flagged that this upload may not depict a road surface. Human review recommended."

                return DetectionResult(
                    detections=detections,
                    analysis_mode="gemini_vision",
                    model_version=f"gemini:{model_name}",
                    summary=summary,
                    warning=warning,
                    raw_metadata={"is_road_scene": is_road, "model_name": model_name},
                )
            except Exception as exc:
                last_err = exc
                err_msg = str(exc).lower()
                # Try next model in chain if model not found / unsupported / unavailable
                if any(k in err_msg for k in ("404", "not found", "unsupported", "deprecated")):
                    logger.warning("Gemini model '%s' unavailable (%s); trying fallback.", model_name, exc)
                    continue
                # For quota / auth / network errors, stop immediately so caller can fall back cleanly
                raise

        raise RuntimeError(f"All configured Gemini models failed: {last_err}")


class LocalCVBaselineDetector:
    """
    Deterministic, zero-dependency computer-vision baseline using NumPy + Pillow.
    Detects prominent dark cavities (pothole/manhole candidates), high-edge crack clusters,
    and blue-gray reflective water patches. Intended as:
      1) A reproducible baseline for academic evaluation comparisons.
      2) An offline fallback when GEMINI_API_KEY is not configured or rate-limited.
    """

    MODEL_VERSION = "local-cv-baseline-v1.0"

    def detect(self, image: Image.Image) -> DetectionResult:
        w, h = image.size
        # Analyze on a compact grid for consistent, fast CPU execution
        gw, gh = 240, 180
        rgb = np.asarray(image.convert("RGB").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        gray = rgb.mean(axis=2)

        # Robust background statistics (median + MAD) so large hazards don't mask themselves
        road_y0 = int(gh * 0.25)
        road_gray = gray[road_y0:, :]
        road_med = float(np.median(road_gray))
        road_mad = max(0.04, float(np.median(np.abs(road_gray - road_med))) * 1.4826)

        # Compute gradient magnitude (texture/crack proxy)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge = np.sqrt(gx * gx + gy * gy)
        road_edge = edge[road_y0:, :]
        edge_med = float(np.median(road_edge))
        edge_mad = max(0.015, float(np.median(np.abs(road_edge - edge_med))) * 1.4826)

        # Score anomalous cells in a 6x8 coarse grid over the central road area
        rows, cols = 6, 8
        cell_h = (gh - road_y0) // rows
        cell_w = gw // cols

        dark_mask = np.zeros((rows, cols), dtype=bool)
        crack_mask = np.zeros((rows, cols), dtype=bool)
        water_mask = np.zeros((rows, cols), dtype=bool)

        for r in range(rows):
            for c in range(cols):
                y1 = road_y0 + r * cell_h
                y2 = y1 + cell_h
                x1 = c * cell_w
                x2 = x1 + cell_w
                g_cell = gray[y1:y2, x1:x2]
                e_cell = edge[y1:y2, x1:x2]
                rgb_cell = rgb[y1:y2, x1:x2]

                c_mean = float(g_cell.mean())
                c_p10 = float(np.percentile(g_cell, 10))
                c_edge = float(e_cell.mean())
                c_edge_hi = float(np.mean(e_cell > (edge_med + 2.5 * edge_mad)))
                b_minus_r = float((rgb_cell[:, :, 2] - rgb_cell[:, :, 0]).mean())

                if c_mean < road_med - 1.3 * road_mad and c_edge > edge_med * 0.9:
                    dark_mask[r, c] = True
                elif (
                    c_edge_hi > 0.14
                    and c_p10 < road_med - 1.0 * road_mad
                    and 1 <= c <= cols - 2
                ):
                    crack_mask[r, c] = True
                elif b_minus_r > 0.08 and float(g_cell.std()) < 0.08:
                    water_mask[r, c] = True

        detections: list[RawDetection] = []
        sx = w / float(gw)
        sy = h / float(gh)

        def _extract_blobs(mask: np.ndarray, hazard_type: str, base_conf: float, reason: str):
            visited = np.zeros_like(mask, dtype=bool)
            for r in range(rows):
                for c in range(cols):
                    if not mask[r, c] or visited[r, c]:
                        continue
                    stack = [(r, c)]
                    visited[r, c] = True
                    coords = []
                    while stack:
                        cr, cc = stack.pop()
                        coords.append((cr, cc))
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                    r_min = min(p[0] for p in coords)
                    r_max = max(p[0] for p in coords)
                    c_min = min(p[1] for p in coords)
                    c_max = max(p[1] for p in coords)

                    px1 = int(max(0, round(c_min * cell_w * sx)))
                    py1 = int(max(0, round((road_y0 + r_min * cell_h) * sy)))
                    px2 = int(min(w, round((c_max + 1) * cell_w * sx)))
                    py2 = int(min(h, round((road_y0 + (r_max + 1) * cell_h) * sy)))

                    # Cap confidence because heuristic baseline is less reliable than trained/VLM detectors
                    area_bonus = min(0.18, len(coords) * 0.03)
                    conf = round(min(0.76, base_conf + area_bonus), 3)
                    detections.append(
                        RawDetection(
                            hazard_type=hazard_type,
                            confidence=conf,
                            bbox=[px1, py1, px2, py2],
                            explanation=reason,
                        )
                    )

        _extract_blobs(
            dark_mask,
            "pothole",
            0.46,
            "Baseline CV flagged a dark, high-contrast cavity relative to surrounding road luminance.",
        )
        _extract_blobs(
            crack_mask,
            "damaged_surface",
            0.42,
            "Baseline CV flagged elevated local edge/texture density consistent with surface cracking.",
        )
        _extract_blobs(
            water_mask,
            "waterlogging",
            0.44,
            "Baseline CV flagged a smooth, cool-toned patch suggestive of standing water.",
        )

        # Keep top 5 detections sorted by confidence to avoid clutter
        detections.sort(key=lambda d: -d.confidence)
        detections = detections[:5]

        summary = (
            f"Local CV baseline analyzed the road region and flagged {len(detections)} candidate region(s). "
            "Configure GEMINI_API_KEY (Google AI Studio free tier) for multimodal semantic verification."
        )
        return DetectionResult(
            detections=detections,
            analysis_mode="local_cv_baseline",
            model_version=self.MODEL_VERSION,
            summary=summary,
            warning="Running in local heuristic baseline mode; treat candidate boxes as rough screening hints.",
            raw_metadata={"road_median_luminance": round(road_med, 3), "road_mad": round(road_mad, 3)},
        )


def run_hazard_detection(
    image: Image.Image,
    settings: Settings,
    provider: Optional[str] = None,
) -> DetectionResult:
    """Route detection according to requested/configured provider with safe fallback."""
    chosen = (provider or settings.detector_provider or "auto").lower().strip()
    baseline = LocalCVBaselineDetector()

    if chosen == "baseline":
        return baseline.detect(image)

    if chosen in ("auto", "gemini") and settings.gemini_configured:
        try:
            return GeminiHazardDetector(settings).detect(image)
        except Exception as exc:
            logger.exception("Gemini Vision detection failed: %s", exc)
            result = baseline.detect(image)
            err_label = str(exc)[:220]
            result.warning = (
                f"Gemini Vision unavailable ({err_label}); fell back to local CV baseline."
            )
            result.raw_metadata["gemini_error"] = err_label
            return result

    # Auto mode without API key, or forced gemini without key
    result = baseline.detect(image)
    if chosen == "gemini" and not settings.gemini_configured:
        result.warning = (
            "GEMINI_API_KEY is not set in .env; fell back to local CV baseline. "
            "Get a free key at https://aistudio.google.com/app/apikey."
        )
    return result


def generate_maintenance_brief(
    report_context: dict[str, Any],
    settings: Settings,
) -> tuple[str, str]:
    """
    Generate an evidence-based maintenance triage brief for human reviewers.
    Uses Gemini free tier when configured; otherwise deterministic template.
    Returns (brief_text, source_label).
    """
    detections = report_context.get("detections", [])
    hazard_list = ", ".join(
        f"{d['hazard_type']} ({d['severity']} severity, model conf {d['confidence']:.2f})"
        for d in detections
    ) or "no hazards detected"

    if settings.gemini_configured:
        try:
            from google import genai
            from google.genai import types

            prompt = f"""Write a concise, objective 3-sentence maintenance inspection brief for a municipal road reviewer based ONLY on the structured facts below.
Rules:
- Keep model confidence separate from physical hazard severity.
- Do NOT claim accident probability or guarantee outcomes.
- Recommend practical human verification steps.

Facts:
- Report ID: {report_context.get('report_id')}
- Location: {report_context.get('location_label') or f"{report_context.get('latitude')}, {report_context.get('longitude')}"} ({report_context.get('location_context')})
- Status: {report_context.get('status')}
- Overall severity: {report_context.get('overall_severity')} (score {report_context.get('severity_score')}/100)
- Maintenance priority score: {report_context.get('priority_score')}/100
- Detections: {hazard_list}
- Pending duplicate candidates: {report_context.get('pending_duplicates', 0)}
- User description: {report_context.get('description') or 'none'}
- User impact note: {report_context.get('user_impact')}
- Synthetic demo data: {report_context.get('is_synthetic', False)}
"""
            client = genai.Client(api_key=settings.gemini_api_key.strip())
            for model_name in settings.gemini_model_chain:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(temperature=0.2),
                    )
                    text = (resp.text or "").strip()
                    if text:
                        return text, f"gemini:{model_name}"
                except Exception as inner_exc:
                    if any(k in str(inner_exc).lower() for k in ("404", "not found", "unsupported", "deprecated")):
                        continue
                    raise
        except Exception as exc:
            logger.warning("Gemini summary fallback triggered: %s", exc)

    # Deterministic evidence-based brief
    dup_note = (
        f"There are {report_context.get('pending_duplicates', 0)} possible duplicate report(s) awaiting human confirmation before merging. "
        if report_context.get("pending_duplicates", 0) > 0
        else "No nearby duplicate candidates are currently flagged. "
    )
    brief = (
        f"Report #{report_context.get('report_id')} ({report_context.get('location_context', 'standard_road').replace('_', ' ')}) "
        f"is ranked at priority score {report_context.get('priority_score')}/100 with overall {report_context.get('overall_severity')} visual severity "
        f"({report_context.get('severity_score')}/100). "
        f"Detected items: {hazard_list}. "
        f"{dup_note}"
        "Verify surface dimensions on site prior to scheduling repair; priority reflects triage urgency, not accident probability."
    )
    return brief, "deterministic_template"
