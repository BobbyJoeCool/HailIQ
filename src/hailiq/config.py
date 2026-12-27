"""Settings read from the environment (.env on Voyager)."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import PrivateAttr, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# LiteLLM provider prefix -> Settings field holding that provider's key
log = logging.getLogger("hailiq")


def _copy_registry(source: Path, dest: Path) -> None:
    """Copy the app registry to its new location atomically, readable only by its owner.

    Args:
        source: Existing registry file (may sit on a read-only mount).
        dest: New registry path; its directory is created (mode 700) if missing.

    Raises:
        OSError: The directory, temp file or rename failed. A partial temp file is removed.

    Side effects:
        Creates `dest`'s directory and writes `dest`.
    """
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = source.read_bytes()
    # Write beside the target, then rename: the rename is atomic on one filesystem, so a
    # reader sees either no file or the whole file.
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".apps-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        # Another process may have finished the copy first; keep theirs.
        if dest.exists():
            os.unlink(tmp)
            return
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


PROVIDER_KEY_FIELDS = {
    "openrouter": "openrouter_api_key",
    "groq": "groq_api_key",
    "gemini": "gemini_api_key",
    "cerebras": "cerebras_api_key",
    "nvidia_nim": "nvidia_nim_api_key",
    "openai": "openai_api_key",
    "elevenlabs": "elevenlabs_api_key",
    "venice": "venice_api_key",
}

# Providers whose key is only set on the dashboard, never in .env: two of them need a second
# value next to the key (KEY_DETAILS), which .env has no place for.
DASHBOARD_PROVIDERS = ("azure", "cloudflare", "deepgram", "deepinfra", "speechify")

# Every provider models.yaml can use.
PROVIDERS = (*PROVIDER_KEY_FIELDS, *DASHBOARD_PROVIDERS)

# Providers called through LiteLLM's OpenAI adapter, because their API follows OpenAI's: where to
# send the call. {detail} is the provider's KEY_DETAILS value.
OPENAI_COMPATIBLE = {
    "cloudflare": "https://api.cloudflare.com/client/v4/accounts/{detail}/ai/v1",
    "deepinfra": "https://api.deepinfra.com/v1/openai",
    "venice": "https://api.venice.ai/api/v1",
}

# Every key the dashboard manages. A "__paid" slot holds a second key for a provider whose main
# key must stay free: models.yaml picks it with `secret_ref: openrouter__paid`.
KEY_SLOTS = (*PROVIDER_KEY_FIELDS, "gemini__paid", "openrouter__paid", *DASHBOARD_PROVIDERS)


# Highest monthly spend limit the dashboard accepts for one key, in dollars: catches typos.
MAX_KEY_LIMIT_USD = 10_000


@dataclass(frozen=True)
class KeyDetail:
    """Describe the one extra value a provider needs next to its key. It is not a secret.

    Attributes:
        label: Name of the value, as the provider's console calls it.
        pattern: Regular expression the whole value must match. It goes into a URL, so it must
            not allow dots, slashes or other URL syntax.
    """

    label: str
    pattern: str


KEY_DETAILS = {
    "azure": KeyDetail("Region", r"[a-z0-9]{3,30}"),  # such as eastus
    "cloudflare": KeyDetail("Account ID", r"[0-9a-f]{32}"),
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
    "venice": "https://api.venice.ai/api/v1/models?type=all",
}

# Where the dashboard test-calls a pasted key before saving it. A GET that needs a valid key
# and costs nothing: OpenRouter's and NVIDIA's model lists answer without one, so OpenRouter
# uses its key-info endpoint instead, and Venice its rate limits for the same reason.
# {detail} is the provider's KEY_DETAILS value.
PROVIDER_KEY_CHECKS = {
    "openrouter": "https://openrouter.ai/api/v1/key",
    "groq": PROVIDER_MODEL_LISTS["groq"],
    "gemini": PROVIDER_MODEL_LISTS["gemini"],
    "cerebras": PROVIDER_MODEL_LISTS["cerebras"],
    "openai": PROVIDER_MODEL_LISTS["openai"],
    "elevenlabs": "https://api.elevenlabs.io/v1/models",
    "azure": "https://{detail}.tts.speech.microsoft.com/cognitiveservices/voices/list",
    # Needs the Workers AI permission on this account, so it checks both values together.
    "cloudflare": "https://api.cloudflare.com/client/v4/accounts/{detail}/ai/models/search",
    "deepgram": "https://api.deepgram.com/v1/projects",
    "deepinfra": "https://api.deepinfra.com/v1/openai/models",
    "speechify": "https://api.speechify.ai/v1/voices",
    "venice": "https://api.venice.ai/api/v1/api_keys/rate_limits",
}
ADMIN_KEY_MIN_LENGTH = 24

if TYPE_CHECKING:
    from .keystore import KeyStore


class Settings(BaseSettings):
    """Read provider credentials, paths, and gateway limits from the environment and dotenv file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    cerebras_api_key: SecretStr | None = None
    nvidia_nim_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    elevenlabs_api_key: SecretStr | None = None
    venice_api_key: SecretStr | None = None

    hailiq_config_dir: Path = Path("config")
    hailiq_apps_path: Path | None = None
    hailiq_db_path: Path = Path("data/hailiq.db")
    # Host address HailIQ is published on (compose.yaml); hailiq-alert calls it there.
    hailiq_bind: str = "127.0.0.1"

    # Request limits. Bodies over this many bytes get 413 before they are parsed.
    hailiq_max_request_bytes: int = 4 * 1024 * 1024
    # Audio uploads (POST /v1/audio/transcriptions): the largest file Groq's free tier takes.
    hailiq_max_audio_bytes: int = 25 * 1000 * 1000
    # Requests one app may have in flight at once; more get 429.
    hailiq_max_inflight_per_app: int = 8
    hailiq_max_audio_inflight: int = 4

    # Admin key for /usage (not an app key). Unset means /usage is turned off.
    hailiq_admin_key: SecretStr | None = None
    # ntfy topic URL for alerts and the weekly model report. Unset means print only.
    hailiq_ntfy_url: str | None = None
    hailiq_ntfy_token: SecretStr | None = None

    # Provider keys come from here once attached (data/provider-keys.json); see keystore.py.
    _keystore: Any = PrivateAttr(default=None)

    @field_validator("hailiq_admin_key")
    @classmethod
    def _admin_key_long_enough(cls, value: SecretStr | None) -> SecretStr | None:
        """Normalize an unset admin password and enforce its minimum length.

        Args:
            value: Optional admin secret read from application settings.

        Returns:
            The original secret when valid, or None when it is blank.

        Raises:
            ValueError: The configured key is too short.
        """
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
        """Resolve the directory used for gateway state.

        Returns:
            The parent directory of the SQLite ledger.
        """
        return self.hailiq_db_path.parent

    @property
    def apps_file(self) -> Path:
        """Resolve the app registry path, moving an existing registry there on first use.

        Compose now points `HAILIQ_APPS_PATH` at `data/apps/apps.yaml` and mounts `config/`
        read-only. An install that still has only `config/apps.yaml` gets a copy at the new
        path (mode 600, written to a temp file then renamed so a concurrent reader never sees
        half a file). The original is left in place as a fallback.

        Returns:
            The local registry path or an explicitly configured writable path.

        Side effects:
            On first use after the move, creates the registry directory and writes the copy.

        Raises:
            ValueError: The existing registry couldn't be copied to the new path.
        """
        legacy = self.hailiq_config_dir / "apps.yaml"
        path = self.hailiq_apps_path or legacy
        if path != legacy and legacy.exists() and not path.exists():
            try:
                _copy_registry(legacy, path)
            except OSError as exc:
                raise ValueError(
                    f"Could not copy the app registry from {legacy} to {path} "
                    f"({type(exc).__name__}); copy it by hand (see deploy/OPERATIONS.md)."
                ) from exc
            log.warning("Copied the app registry from %s to %s", legacy, path)
        return path

    @property
    def models_file(self) -> Path:
        """Resolve the configured catalog file.

        Returns:
            The models.yaml path inside the config directory.
        """
        return self.hailiq_config_dir / "models.yaml"

    @property
    def keys_file(self) -> Path:
        """Resolve the private provider key store file.

        Returns:
            The provider-keys.json path in the data directory.
        """
        return self.data_dir / "provider-keys.json"

    @property
    def keystore(self) -> KeyStore | None:
        """Expose the currently attached provider key store.

        Returns:
            The loaded key store or None before attachment.
        """
        return self._keystore

    def attach_keystore(self) -> KeyStore:
        """Attach the provider key store, creating it from existing environment keys during first
        initialization.

        Returns:
            The active private key store.

        Raises:
            KeyStoreError: The existing file contains invalid entries.
            OSError: The file cannot be created.
        """
        from .keystore import KeyStore

        if self._keystore is None:
            self._keystore = KeyStore.open(self.keys_file, self)
        return self._keystore

    def key_for(self, provider: str) -> str | None:
        """Resolve the active credential for a provider or secret slot.

        Args:
            provider: Provider identifier or named secret slot.

        Returns:
            The raw key from the store, or from the environment before a store is attached.
        """
        if self._keystore is not None:
            return self._keystore.get(provider)
        return self.env_key_for(provider)

    def detail_for(self, slot: str) -> str | None:
        """Look up the extra value stored with a key, such as Azure's region.

        Args:
            slot: Provider identifier or named secret slot.

        Returns:
            The stored value, or None when there is none or no store is attached.
        """
        return self._keystore.detail(slot) if self._keystore is not None else None

    def env_key_for(self, provider: str) -> str | None:
        """Read and normalize a provider credential from its settings field.

        Args:
            provider: Provider identifier associated with a settings field.

        Returns:
            The trimmed key or None if there is no configured value.
        """
        field = PROVIDER_KEY_FIELDS.get(provider)
        secret = getattr(self, field, None) if field else None
        value = secret.get_secret_value().strip() if secret else ""
        return value or None


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process on first access.

    Returns:
        The cached settings instance.

    Raises:
        ValidationError: Environment or dotenv settings are invalid.
    """
    return Settings()
