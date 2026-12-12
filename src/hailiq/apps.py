"""App registry: which apps may call HailIQ, stored as key hashes in apps.yaml."""

import hashlib
import hmac
import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

MODES = ("free", "free-first", "paid")
PRIVACY_LEVELS = ("open", "no-train")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class App:
    name: str
    key_sha256: str
    enabled: bool = True
    default_mode: str = "free"
    default_privacy: str = "no-train"  # the safe default when apps.yaml doesn't say
    paid_allowed: bool = False


class AppRegistry:
    def __init__(self, apps: list[App]):
        self._apps = apps

    @classmethod
    def from_file(cls, path: Path) -> "AppRegistry":
        if not path.exists():
            log.warning("No app registry at %s: every request will be rejected", path)
            return cls([])
        data = yaml.safe_load(path.read_text()) or {}
        apps = []
        for name, entry in (data.get("apps") or {}).items():
            entry = entry or {}
            key_hash = str(entry.get("key_sha256", "")).lower()
            if len(key_hash) != 64:
                raise ValueError(f"apps.yaml: app {name!r} has no valid key_sha256")
            mode = entry.get("default_mode", "free")
            privacy = entry.get("default_privacy", "no-train")
            if mode not in MODES:
                raise ValueError(f"apps.yaml: app {name!r} default_mode must be one of {MODES}")
            if privacy not in PRIVACY_LEVELS:
                raise ValueError(
                    f"apps.yaml: app {name!r} default_privacy must be one of {PRIVACY_LEVELS}"
                )
            apps.append(
                App(
                    name=name,
                    key_sha256=key_hash,
                    enabled=bool(entry.get("enabled", True)),
                    default_mode=mode,
                    default_privacy=privacy,
                    paid_allowed=bool(entry.get("paid_allowed", False)),
                )
            )
        return cls(apps)

    def find(self, key: str) -> App | None:
        """Return the app this key belongs to. Compares every hash in constant time."""
        candidate = hash_key(key)
        match = None
        for app in self._apps:
            if hmac.compare_digest(app.key_sha256, candidate):
                match = app
        return match

    def __len__(self) -> int:
        return len(self._apps)
