from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CODETRACE_",
        case_sensitive=False,
        extra="ignore",
    )

    env: str = "development"
    log_level: str = "INFO"
    database_url: str = "sqlite:///./data/local/codetrace.db"
    artifact_dir: Path = Path("./artifacts")
    bootstrap_demo: bool = True
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    api_url: str = "http://localhost:8000"
    api_key: str = ""

    github_token: str = ""
    github_api_url: str = "https://api.github.com"
    github_request_timeout: float = 30.0

    max_sequence_length: int = 80
    min_sequence_length: int = 3
    mastery_threshold: float = 0.60
    default_seed: int = 42
    upload_dir: Path = Path("./data/local/uploads")
    model_dir: Path = Path("./artifacts")

    device: str = "auto"
    neural_epochs: int = Field(default=12, ge=1, le=200)
    neural_batch_size: int = Field(default=32, ge=2, le=2048)
    neural_learning_rate: float = Field(default=0.003, gt=0, le=1)

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    def ensure_directories(self) -> None:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


def reset_settings_cache() -> None:
    """Test helper for switching environment variables between test cases."""
    get_settings.cache_clear()
