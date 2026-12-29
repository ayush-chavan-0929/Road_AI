from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import map_hotspots, reports, system
from app.core.config import PROJECT_ROOT, get_settings
from app.core.database import SessionLocal, init_db
from app.services.seed_service import seed_demo_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.resolved_upload_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    if settings.auto_seed_demo_data:
        db = SessionLocal()
        try:
            seed_demo_data(db, settings, force=False)
        finally:
            db.close()
    logger.info(
        "%s v%s started (provider=%s, gemini_configured=%s, model=%s)",
        settings.app_name,
        settings.app_version,
        settings.detector_provider,
        settings.gemini_configured,
        settings.gemini_model,
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RoadGuard AI API",
        version=settings.app_version,
        description=(
            "Computer-vision and geospatial road-hazard detection, severity estimation, "
            "duplicate-candidate screening, hotspot mapping, and explainable maintenance "
            "prioritisation API. Supports Google Gemini (AI Studio / MakerSuite free tier) "
            "with a deterministic local CV baseline fallback."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API routers
    app.include_router(system.router)
    app.include_router(reports.router)
    app.include_router(map_hotspots.router)

    # Controlled uploaded image serving
    app.mount(
        "/uploads",
        StaticFiles(directory=str(settings.resolved_upload_dir)),
        name="uploads",
    )

    # Zero-build SPA frontend mounted cleanly
    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="frontend_static")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
