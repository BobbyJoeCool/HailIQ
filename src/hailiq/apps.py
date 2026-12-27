"""App registry: which apps may call HailIQ, stored as key hashes in apps.yaml."""

import hashlib
import hmac
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .catalog import load_yaml
from .config import MAX_KEY_LIMIT_USD

log = logging.getLogger(__name__)

MODES = ("free", "free-first", "paid")
PRIVACY_LEVELS = ("open", "no-train")
MAX_BUDGET_USD = MAX_KEY_LIMIT_USD  # the dashboard reads both amounts the same way


def hash_key(key: str) -> str:
    """Derive the digest stored in the app registry from a raw app credential.

    Args:
        key: Raw application key.

    Returns:
        The app key's SHA-256 hex digest.
    """
    return hashlib.sha256(key.encode()).hexdigest()


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RegistryError(ValueError):
    """Report invalid app registry contents or an unsafe reload."""

    pass


@dataclass(frozen=True)
class App:
    """Store one application's key digest, enabled state, and routing and privacy policy.

    Attributes:
        name: Application identifier used in the registry and request reports.
        key_sha256: SHA-256 digest of the bearer key.
        enabled: Whether the app is allowed to authenticate.
        default_mode: Billing mode used when the app supplies no override.
        default_privacy: Privacy policy used when the app supplies no override.
        paid_allowed: Whether the app can use paid model routes.
        min_privacy: Optional minimum privacy level required on every request.
        monthly_budget_usd: Optional limit on this app's own paid spend per UTC month.
        counts_toward_total: Whether its spend counts toward the overall total and cap.
    """

    name: str
    key_sha256: str
    enabled: bool = True
    default_mode: str = "free"
    default_privacy: str = "no-train"  # the safe default when apps.yaml doesn't say
    paid_allowed: bool = False
    # When set to no-train, a request from this app can't ask for open: the key itself is
    # safe to hand to something that sends sensitive data.
    min_privacy: str | None = None
    monthly_budget_usd: float | None = None
    # False: the app's own budget is its only spending limit, so it must have one.
    counts_toward_total: bool = True


def _budget(name: str, entry: dict) -> float | None:
    """Read an app's optional monthly budget.

    Args:
        name: App name used in the error
        entry: App mapping from YAML.

    Returns:
        The budget in dollars, or None when the app has none.

    Raises:
        RegistryError: The value isn't a dollar amount of 0 or more.
    """
    value = entry.get("monthly_budget_usd")
    if value is None:
        return None
    # YAML's true is also an int in Python, and .nan and .inf are valid YAML floats.
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not 0 <= value <= MAX_BUDGET_USD
        or not math.isfinite(value)
    ):
        raise RegistryError(
            f"apps.yaml: app {name!r} monthly_budget_usd must be a dollar amount "
            f"from 0 to {MAX_BUDGET_USD:,}, not {value!r}"
        )
    return float(value)


def _bool(name: str, entry: dict, key: str, default: bool) -> bool:
    """Read a strict boolean from an app entry.

    Args:
        name: App name used in the error
        entry: App mapping from YAML
        key: Name of the boolean setting
        default: Value used when the setting is omitted.

    Returns:
        The configured flag or its default.

    Raises:
        RegistryError: The field is present with a non-boolean value.
    """
    value = entry.get(key, default)
    if not isinstance(value, bool):
        raise RegistryError(f"apps.yaml: app {name!r} {key} must be true or false, not {value!r}")
    return value


def parse_registry(data, *, where: str = "apps.yaml") -> list[App]:
    """Validate app identities, digests and policy settings.

    Args:
        data: Decoded YAML document
        where: Source label included in validation errors.

    Returns:
        The parsed list of application records.

    Raises:
        RegistryError: An entry has invalid settings or a duplicate key digest.
    """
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
        budget = _budget(name, entry)
        counts = _bool(name, entry, "counts_toward_total", True)
        if not counts and budget is None:
            raise RegistryError(
                f"{where}: app {name!r} needs a monthly budget, because its spend doesn't count "
                "toward the overall total and nothing else would limit it"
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
                monthly_budget_usd=budget,
                counts_toward_total=counts,
            )
        )
    return apps


class AppRegistry:
    """Store app policy and look up callers by hashed credentials."""

    def __init__(self, apps: list[App]):
        """Keep the parsed application records for registry lookups.

        Args:
            apps: Applications to make available to the gateway.
        """
        self._apps = apps

    @classmethod
    def from_file(cls, path: Path, *, reload: bool = False) -> "AppRegistry":
        """Load and validate an app registry from disk.

        Args:
            path: Path to the app registry
            reload: Require an existing registry when replacing running configuration.

        Returns:
            The parsed registry, or an empty registry at startup if the file is absent.

        Raises:
            RegistryError: Reload has no file or the registry is invalid.
            OSError: The file cannot be read.
        """
        if not path.exists():
            if reload:
                raise RegistryError(f"{path} is missing")
            log.warning("No app registry at %s: every request will be rejected", path)
            return cls([])
        return cls(parse_registry(load_yaml(path.read_text()), where=str(path.name)))

    def find(self, key: str) -> App | None:
        """Compare the presented key digest with each registered digest in constant time.

        Args:
            key: Raw bearer credential presented by an app.

        Returns:
            The matching app or None.
        """
        candidate = hash_key(key)
        match = None
        for app in self._apps:
            if hmac.compare_digest(app.key_sha256, candidate):
                match = app
        return match

    def get(self, name: str) -> App | None:
        """Look up an app by registered name.

        Args:
            name: Registered app identifier.

        Returns:
            The application record or None.
        """
        return next((a for a in self._apps if a.name == name), None)

    def apps(self) -> list[App]:
        """List applications registered with the gateway.

        Returns:
            A list of application records, including disabled apps.
        """
        return list(self._apps)

    def enabled_count(self) -> int:
        """Count registered apps that can authenticate.

        Returns:
            The number of enabled apps.
        """
        return sum(a.enabled for a in self._apps)

    def __len__(self) -> int:
        """Count every registered app.

        Returns:
            The number of enabled and disabled apps.
        """
        return len(self._apps)
