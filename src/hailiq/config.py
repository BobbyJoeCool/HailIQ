"""Settings read from the environment (.env on Voyager)."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# LiteLLM provider prefix -> Settings field holding that provider's key
PROVIDER_KEY_FIELDS = {
    "openrouter": "openrouter_api_key",
    "groq": "groq_api_key",
    "gemini": "gemini_api_key",
    "cerebras": "cerebras_api_key",
    "mistral": "mistral_api_key",
    "nvidia_nim": "nvidia_nim_api_key",
    "openai": "openai_api_key",
    "elevenlabs": "elevenlabs_api_key",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    cerebras_api_key: SecretStr | None = None
    mistral_api_key: SecretStr | None = None
    nvidia_nim_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    elevenlabs_api_key: SecretStr | None = None

    hailiq_config_dir: Path = Path("config")
    hailiq_db_path: Path = Path("data/hailiq.db")

    @property
    def apps_file(self) -> Path:
        return self.hailiq_config_dir / "apps.yaml"

    @property
    def models_file(self) -> Path:
        return self.hailiq_config_dir / "models.yaml"

    def key_for(self, provider: str) -> str | None:
        field = PROVIDER_KEY_FIELDS.get(provider)
        secret = getattr(self, field, None) if field else None
        value = secret.get_secret_value().strip() if secret else ""
        return value or None


@lru_cache
def get_settings() -> Settings:
    return Settings()
