"""Settings read from the environment (.env on Voyager)."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: SecretStr | None = None

    hailiq_phase1_model: str = "openrouter/google/gemma-4-31b-it:free"
    hailiq_request_timeout: float = 60.0
    hailiq_config_dir: Path = Path("config")
    hailiq_db_path: Path = Path("data/hailiq.db")

    @property
    def apps_file(self) -> Path:
        return self.hailiq_config_dir / "apps.yaml"


@lru_cache
def get_settings() -> Settings:
    return Settings()
