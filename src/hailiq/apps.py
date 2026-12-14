"""App registry: which apps may call HailIQ, stored as key hashes in apps.yaml."""

import hashlib
import hmac
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .catalog import load_yaml

log = logging.getLogger(__name__)

MODES = ("free", "free-first", "paid")
PRIVACY_LEVELS = ("open", "no-train")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class App:
    name: str
    key_sha256: str
    enabled: bool = True
    default_mode: str = "free"
    default_privacy: str = "no-train"  # the safe default when apps.yaml doesn't say
    paid_allowed: bool = False
    # When set to no-train, a request from this app can't ask for open: the key itself is
    # safe to hand to something that sends sensitive data.
    min_privacy: str | None = None


def _bool(name: str, entry: dict, key: str, default: bool) -> bool:
    value = entry.get(key, default)
    if not isinstance(value, bool):
        raise RegistryError(f"apps.yaml: app {name!r} {key} must be true or false, not {value!r}")
    return value


def parse_registry(data, *, where: str = "apps.yaml") -> list[App]:
    if data is None:
        raise RegistryError(f"{where} is empty")
    if not isinstance(data, dict) or not isinstance(data.get("apps", {}) or {}, dict):
        raise RegistryError(f"{where}: expected 'apps:' with one entry per app")
    apps: list[App] = []
    hashes: dict[str, str] = {}
    for name, entry in (data.get("apps") or {}).items():
        if not isinstance(entry, dict):
            raise RegistryError(f"{where}: app {name!r} must be a mapping")
        key_hash = entry.get("key_sha256")
        if not isinstance(key_hash, str) or not _HEX64.match(key_hash.lower()):
            raise RegistryError(f"{where}: app {name!r} has no valid key_sha256 (64 hex digits)")
        key_hash = key_hash.lower()
        if key_hash in hashes:
            raise RegistryError(
                f"{where}: apps {hashes[key_hash]!r} and {name!r} have the same key; rotate one"
            )
        hashes[key_hash] = str(name)
        mode = entry.get("default_mode", "free")
        privacy = entry.get("default_privacy", "no-train")
        minimum = entry.get("min_privacy")
        if mode not in MODES:
            raise RegistryError(f"{where}: app {name!r} default_mode must be one of {MODES}")
        if privacy not in PRIVACY_LEVELS:
            raise RegistryError(
                f"{where}: app {name!r} default_privacy must be one of {PRIVACY_LEVELS}"
            )
        if minimum not in (None, *PRIVACY_LEVELS):
            raise RegistryError(
                f"{where}: app {name!r} min_privacy must be one of {PRIVACY_LEVELS}"
            )
        if minimum == "no-train" and privacy == "open":
            raise RegistryError(
                f"{where}: app {name!r} default_privacy open is below its min_privacy no-train"
            )
        apps.append(
            App(
                name=str(name),
                key_sha256=key_hash,
                enabled=_bool(name, entry, "enabled", True),
                default_mode=mode,
                default_privacy=privacy,
                paid_allowed=_bool(name, entry, "paid_allowed", False),
                min_privacy=minimum,
            )
        )
    return apps


class AppRegistry:
    def __init__(self, apps: list[App]):
        self._apps = apps

    @classmethod
    def from_file(cls, path: Path, *, reload: bool = False) -> "AppRegistry":
        """At startup a missing file means "no apps yet". On reload it is an error, so a file
        caught mid-edit or deleted by mistake never replaces a working registry."""
        if not path.exists():
            if reload:
                raise RegistryError(f"{path} is missing")
            log.warning("No app registry at %s: every request will be rejected", path)
            return cls([])
        return cls(parse_registry(load_yaml(path.read_text()), where=str(path.name)))

    def find(self, key: str) -> App | None:
        """Return the app this key belongs to. Compares every hash in constant time."""
        candidate = hash_key(key)
        match = None
        for app in self._apps:
            if hmac.compare_digest(app.key_sha256, candidate):
                match = app
        return match

    def get(self, name: str) -> App | None:
        return next((a for a in self._apps if a.name == name), None)

    def apps(self) -> list[App]:
        return list(self._apps)

    def enabled_count(self) -> int:
        return sum(a.enabled for a in self._apps)

    def __len__(self) -> int:
        return len(self._apps)
