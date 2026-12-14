"""Settings read from the environment (.env on Voyager)."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# LiteLLM provider prefix -> Settings field holding that provider's key
PROVIDER_KEY_FIELDS = {
    "openrouter": "openrouter_api_key",
    "groq": "groq_api_key",
    "gemini": "gemini_api_key",
    "cerebras": "cerebras_api_key",
    "nvidia_nim": "nvidia_nim_api_key",
    "openai": "openai_api_key",
    "elevenlabs": "elevenlabs_api_key",
}

# Where each provider lists the models a key can use (hailiq-watch-models).
# Gemini takes its key in a header and pages its list; the rest are OpenAI-style /models.
PROVIDER_MODEL_LISTS = {
    "openrouter": "https://openrouter.ai/api/v1/models",
    "groq": "https://api.groq.com/openai/v1/models",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models",
    "cerebras": "https://api.cerebras.ai/v1/models",
    "nvidia_nim": "https://integrate.api.nvidia.com/v1/models",
    "openai": "https://api.openai.com/v1/models",
}

ADMIN_KEY_MIN_LENGTH = 24


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    cerebras_api_key: SecretStr | None = None
    nvidia_nim_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    elevenlabs_api_key: SecretStr | None = None

    hailiq_config_dir: Path = Path("config")
    hailiq_db_path: Path = Path("data/hailiq.db")
    # Host address HailIQ is published on (compose.yaml); hailiq-alert calls it there.
    hailiq_bind: str = "127.0.0.1"

    # Request limits. Bodies over this many bytes get 413 before they are parsed.
    hailiq_max_request_bytes: int = 4 * 1024 * 1024
    # Requests one app may have in flight at once; more get 429.
    hailiq_max_inflight_per_app: int = 8

    # Admin key for /usage (not an app key). Unset means /usage is turned off.
    hailiq_admin_key: SecretStr | None = None
    # ntfy topic URL for alerts and the weekly model report. Unset means print only.
    hailiq_ntfy_url: str | None = None
    hailiq_ntfy_token: SecretStr | None = None

    @field_validator("hailiq_admin_key")
    @classmethod
    def _admin_key_long_enough(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None or not value.get_secret_value().strip():
            return None
        if len(value.get_secret_value().strip()) < ADMIN_KEY_MIN_LENGTH:
            raise ValueError(
                f"HAILIQ_ADMIN_KEY must be at least {ADMIN_KEY_MIN_LENGTH} characters "
                "(make one with: hailiq-new-key --admin)"
            )
        return value

    @property
    def data_dir(self) -> Path:
        return self.hailiq_db_path.parent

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
