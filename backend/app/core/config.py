from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RoadGuard AI"
    app_version: str = "1.0.0"

    # Google AI Studio / MakerSuite free tier configuration
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_fallback_models: str = Field(
        default="gemini-flash-latest,gemini-3.8-flash",
        alias="GEMINI_FALLBACK_MODELS",
    )

    # Detector selection: auto | gemini | baseline
    detector_provider: str = Field(default="auto", alias="DETECTOR_PROVIDER")

    # Database (SQLite zero-setup default; Postgres+PostGIS supported via DATABASE_URL)
    database_url: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'data' / 'roadguard.db').as_posix()}",
        alias="DATABASE_URL",
    )

    # Storage & validation
    upload_dir: str = Field(default=str(PROJECT_ROOT / "data" / "uploads"), alias="UPLOAD_DIR")
    sample_dir: str = Field(default=str(PROJECT_ROOT / "data" / "synthetic_samples"))
    max_upload_mb: int = Field(default=10, alias="MAX_UPLOAD_MB")
    max_image_dimension: int = Field(default=4096, alias="MAX_IMAGE_DIMENSION")

    # Runtime
    auto_seed_demo_data: bool = Field(default=True, alias="AUTO_SEED_DEMO_DATA")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000",
        alias="CORS_ORIGINS",
    )

    # Duplicate search thresholds
    duplicate_radius_meters: float = 150.0
    duplicate_time_window_days: int = 30
    duplicate_image_threshold: float = 0.72
    duplicate_text_threshold: float = 0.25

    # Hotspot clustering
    hotspot_radius_meters: float = 250.0
    hotspot_min_reports: int = 2

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def gemini_model_chain(self) -> list[str]:
        chain = [self.gemini_model.strip()] if self.gemini_model.strip() else []
        for item in self.gemini_fallback_models.split(","):
            m = item.strip()
            if m and m not in chain:
                chain.append(m)
        return chain

    @property
    def resolved_upload_dir(self) -> Path:
        p = Path(self.upload_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_sample_dir(self) -> Path:
        p = Path(self.sample_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
