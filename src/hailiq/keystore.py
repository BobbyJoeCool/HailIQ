"""Provider keys, kept in data/provider-keys.json (mode 600, owned by the container).

The dashboard edits this file; .env keeps start-up settings and the admin key. On first start
the file doesn't exist yet, so the provider keys in .env are copied into it. From then on the
file is the only source, and a key still in .env is ignored (a warning names the provider).

Key values are never logged, returned by `status()`, or written anywhere but this file.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from .catalog import secret_provider
from .config import KEY_DETAILS, KEY_SLOTS, MAX_KEY_LIMIT_USD, PROVIDER_KEY_FIELDS

if TYPE_CHECKING:
    from .config import Settings

log = logging.getLogger("hailiq.keystore")

FILENAME = "provider-keys.json"
VERSION = 1
MAX_KEY_LENGTH = 512
FREE_VERIFICATION_DAYS = 30


class KeyStoreError(ValueError):
    """The keys file is malformed. The message never contains a key value."""


@dataclass(frozen=True)
class KeyStatus:
    """Show whether a provider key is set, its safe suffix and when it changed.

    Attributes:
        provider: Provider slot represented by the status row.
        is_set: Whether the slot holds a key.
        last4: Safe display suffix for a sufficiently long credential.
        changed_at: UTC time of the last recorded key replacement.
        detail: The extra value stored with the key (KEY_DETAILS), if the provider needs one.
        free: Whether the operator confirmed the key can't be charged.
        free_until: When that confirmation runs out, for a key that free models use.
        limit_usd: Monthly spend limit HailIQ keeps for the key, if one is set.
    """

    provider: str
    is_set: bool
    last4: str | None = None
    changed_at: str | None = None
    detail: str | None = None
    free: bool = False
    free_until: str | None = None
    limit_usd: float | None = None


def _now() -> str:
    """Get a UTC timestamp for a credential change.

    Returns:
        The current timestamp to second precision.
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_key(provider: str, value: str) -> str:
    """Normalize and validate a proposed provider credential.

    Args:
        provider: Provider or named credential slot
        value: Raw input key.

    Returns:
        The trimmed key to store.

    Raises:
        KeyStoreError: The slot is unknown or the key has an invalid shape.
    """
    if secret_provider(provider) is None:
        raise KeyStoreError("Unknown provider credential slot.")
    value = value.strip()
    if not value:
        raise KeyStoreError("The key is empty.")
    if len(value) > MAX_KEY_LENGTH:
        raise KeyStoreError(f"The key is longer than {MAX_KEY_LENGTH} characters.")
    if any(ch.isspace() or not ch.isprintable() for ch in value):
        raise KeyStoreError("The key contains spaces or control characters.")
    return value


def clean_detail(provider: str, value: str) -> str | None:
    """Normalize and validate the extra value some providers need next to their key.

    Args:
        provider: Provider or named credential slot.
        value: Raw input, such as an Azure region or a Cloudflare account ID.

    Returns:
        The value to store, or None for a provider that needs none.

    Raises:
        KeyStoreError: The provider needs a value and this one is missing or malformed.
    """
    spec = KEY_DETAILS.get(provider)
    if spec is None:
        return None
    value = value.strip().lower()
    if not re.fullmatch(spec.pattern, value):
        raise KeyStoreError(f"The {spec.label} is missing or isn't in the expected form.")
    return value


def clean_limit(value: str) -> float | None:
    """Read a monthly spend limit typed on the dashboard.

    Args:
        value: Raw input in dollars, such as "5", "$5.00" or blank.

    Returns:
        The limit rounded down to a cent, or None for a blank value (no limit).

    Raises:
        KeyStoreError: The value isn't an amount from 0 to MAX_KEY_LIMIT_USD.
    """
    value = value.strip()
    if not value:
        return None
    value = value.removeprefix("$").strip()
    # Digits only: float() would also take "nan", "1e9" and "1_000".
    if not re.fullmatch(r"[0-9]{1,6}(\.[0-9]{1,2})?", value) or float(value) > MAX_KEY_LIMIT_USD:
        raise KeyStoreError(
            f"The limit must be a dollar amount from 0 to {MAX_KEY_LIMIT_USD:,}, such as 5 or 7.50."
        )
    return float(value)


class KeyStore:
    """Manage the private credential file and its billing verification records."""

    def __init__(self, path: Path, entries: dict[str, dict] | None = None):
        """Initialize the in-memory view and its writer lock.

        Args:
            path: Private credential store file.
            entries: Validated entries loaded from disk, if any.
        """
        self.path = path
        self._entries: dict[str, dict] = entries or {}
        self._write_lock = threading.Lock()

    # --- reading ------------------------------------------------------------

    @classmethod
    def open(cls, path: Path, settings: Settings | None = None) -> KeyStore:
        """Load the private key store or create it from configured environment keys.

        Args:
            path: Path to the mode-600 credential file
            settings: Optional settings used for initial key import.

        Returns:
            The key store loaded for this process.

        Raises:
            KeyStoreError: An existing file is malformed.
            OSError: The store could not be initialized.
        """
        if path.exists():
            store = cls(path, _parse(path))
            if settings is not None:
                store._warn_env_ignored(settings)
            return store
        entries = {}
        if settings is not None:
            stamp = _now()
            for provider in PROVIDER_KEY_FIELDS:
                value = settings.env_key_for(provider)
                if value:
                    entries[provider] = {"key": value, "changed_at": stamp}
        store = cls(path, entries)
        store._save()
        if entries:
            log.info(
                "Copied %d provider key(s) from .env into %s: %s",
                len(entries),
                path.name,
                ", ".join(sorted(entries)),
            )
        return store

    def reload(self) -> None:
        """Replace the in-memory credential view with the current on-disk contents.

        Raises:
            KeyStoreError: The file cannot be loaded or validated.
        """
        self._entries = _parse(self.path)

    def get(self, provider: str) -> str | None:
        """Look up a raw key for provider dispatch.

        Args:
            provider: Provider or named credential slot.

        Returns:
            The stored secret, or None if the slot is empty.
        """
        entry = self._entries.get(provider)
        return entry["key"] if entry else None

    def detail(self, provider: str) -> str | None:
        """Look up the extra value stored with a key.

        Args:
            provider: Provider or named credential slot.

        Returns:
            The stored value, or None if there is none.
        """
        return self._entries.get(provider, {}).get("detail")

    def is_free(self, slot: str) -> bool:
        """Tell whether the operator confirmed this key can't be charged.

        Stays true after the confirmation runs out: free models then stop, and paid ones still
        may not use the key.

        Args:
            slot: Provider or named credential slot.

        Returns:
            Whether paid calls must not use the key.
        """
        return self._entries.get(slot, {}).get("free", False)

    def limit_for(self, slot: str) -> float | None:
        """Look up a key's own monthly spend limit.

        Args:
            slot: Provider or named credential slot.

        Returns:
            Dollars per UTC month, or None when only the overall cap applies.
        """
        return self._entries.get(slot, {}).get("limit_usd")

    def billing_state(self, slot: str) -> str:
        """Describe a key's billing settings, to notice that they changed.

        Args:
            slot: Provider or named credential slot.

        Returns:
            Text that differs whenever Free, its confirmations or the limit differ.
        """
        entry = self._entries.get(slot, {})
        state = [entry.get("free", False), entry.get("limit_usd"), entry.get("verified_free", {})]
        return json.dumps(state, sort_keys=True)

    def set_billing(
        self,
        slot: str,
        *,
        identity: bytes | None,
        free: bool,
        limit_usd: float | None,
        routes: dict[str, list[str]],
    ) -> None:
        """Save whether a key is free or has a monthly spend limit.

        Marking it free confirms zero overage for the given models, as
        `hailiq-check-models --confirm-zero-overage` does. Unmarking it withdraws every
        confirmation, so the free models that use the key stop.

        Args:
            slot: Credential slot to change.
            identity: Digest (see `identities`) of the key the operator was looking at, so a
                confirmation can't land on a key that replaced it meanwhile.
            free: Whether the operator confirmed the key can't be charged.
            limit_usd: Monthly limit for a key that can be charged; dropped for a free key.
            routes: Free models that use the key, by credential profile.

        Raises:
            KeyStoreError: The slot has no key, or its key changed.
            OSError: The change could not be written.
        """
        with self._write_lock, _locked(self.path.with_name(self.path.name + ".lock")):
            entries = _parse(self.path)
            entry = entries.get(slot)
            if entry is None:
                raise KeyStoreError("Set a key first.")
            if hashlib.sha256(entry["key"].encode()).digest() != identity:
                raise KeyStoreError("The key changed meanwhile. Check it and try again.")
            proofs = {name: _proof(entry["key"], models) for name, models in routes.items()}
            entry = {**entry, "free": free, "verified_free": proofs if free else {}}
            entry.pop("limit_usd", None)
            if limit_usd is not None and not free:
                entry["limit_usd"] = limit_usd
            entries[slot] = entry
            self._write(entries)
            self._entries = entries

    def refuse_duplicate(self, slot: str, value: str, entries: dict | None = None) -> None:
        """Refuse a key that another slot of the same provider already holds.

        One key in both a free and a paid slot would defeat keeping the two apart.

        Args:
            slot: Slot the key is meant for.
            value: Cleaned key.
            entries: Entries to check against; defaults to the ones in memory.

        Raises:
            KeyStoreError: Another slot holds this key.
        """
        for other, entry in (self._entries if entries is None else entries).items():
            same_provider = secret_provider(other) == secret_provider(slot)
            if other != slot and same_provider and entry["key"] == value:
                raise KeyStoreError(
                    f"This key is already in {other}. Free and paid use need separate keys."
                )

    def identities(self) -> dict[str, bytes]:
        """Fingerprint current credential values for change detection.

        Returns:
            In-memory byte digests keyed by credential slot.
        """
        return {
            ref: hashlib.sha256(entry["key"].encode()).digest()
            for ref, entry in self._entries.items()
        }

    def verified_free_key(self, ref: str, profile: str, model: str) -> str | None:
        """Return a key whose exact model endpoint has current zero-overage evidence.

        Args:
            ref: Secret slot associated with the profile.
            profile: Operator-verified billing profile.
            model: Exact model ID authorized by that verification.

        Returns:
            The key if verified, otherwise None.
        """
        entry = self._entries.get(ref, {})
        proof = entry.get("verified_free", {}).get(profile)
        if (
            proof is not None
            and model in proof["models"]
            and proof.get("credential_identity")
            == hashlib.sha256(entry["key"].encode()).hexdigest()
        ):
            expires = datetime.fromisoformat(proof["expires_at"])
            if datetime.now(UTC) < expires:
                return entry["key"]
        return None

    def free_verification(self, ref: str, profile: str) -> dict | None:
        """Return a profile's saved verification if it still matches the slot's current key.

        Used to report missing or expiring approvals; routing uses `verified_free_key`.

        Args:
            ref: Secret slot associated with the profile.
            profile: Catalog billing profile name.

        Returns:
            The verification record (`expires_at`, `models`), or None when the slot has no key,
            no verification for the profile, or a verification made for a different key.
        """
        entry = self._entries.get(ref)
        if not entry:
            return None
        proof = entry.get("verified_free", {}).get(profile)
        # A verification recorded for an older key doesn't cover the key now in the slot.
        if (
            proof is None
            or proof.get("credential_identity") != hashlib.sha256(entry["key"].encode()).hexdigest()
        ):
            return None
        return proof

    def verify_free(self, ref: str, profile: str, models: list[str]) -> None:
        """Save the operator's time-limited verification for the current key and endpoints.

        Args:
            ref: Secret slot checked in the provider's console.
            profile: Catalog profile using that slot.
            models: Exact endpoints verified to have no paid overage.

        Raises:
            KeyStoreError: The slot has no credential or the endpoint list is empty.
            OSError: The verification could not be written.
        """
        with self._write_lock:
            # Re-read under the same file lock used by the dashboard so a concurrent key
            # rotation cannot cause evidence to be applied to a different credential.
            with _locked(self.path.with_name(self.path.name + ".lock")):
                entries = _parse(self.path)
                entry = entries.get(ref)
                if entry is None or self.get(ref) != entry.get("key") or not models:
                    raise KeyStoreError("The credential has changed or the profile has no routes.")
                proof = dict(entry.get("verified_free", {}))
                proof[profile] = _proof(entry["key"], models)
                entries[ref] = {**entry, "verified_free": proof, "free": True}
                entries[ref].pop("limit_usd", None)  # a free key spends nothing
                self._write(entries)
                self._entries = entries

    def status(self) -> list[KeyStatus]:
        """Report the presence and safe display suffix of each dashboard-managed slot.

        Returns:
            Credential status rows with at most the last four characters of any key.
        """
        out = []
        for provider in KEY_SLOTS:
            entry = self._entries.get(provider)
            if entry:
                key = entry["key"]
                out.append(
                    KeyStatus(
                        provider,
                        True,
                        key[-4:] if len(key) >= 12 else None,
                        entry.get("changed_at"),
                        entry.get("detail"),
                        entry.get("free", False),
                        min(
                            (p["expires_at"] for p in entry.get("verified_free", {}).values()),
                            default=None,
                        ),
                        entry.get("limit_usd"),
                    )
                )
            else:
                out.append(KeyStatus(provider, False))
        return out

    # --- writing ------------------------------------------------------------

    def set(self, provider: str, value: str, detail: str = "") -> None:
        """Replace a credential and clear its earlier billing verification.

        The slot's spend limit stays: it is about the slot, and this month's spend counts on.

        Args:
            provider: Provider credential slot to replace.
            value: New provider key.
            detail: Extra value for a provider in KEY_DETAILS; ignored for the others.

        Raises:
            KeyStoreError: The slot, key or extra value is invalid, or another slot of the
                provider holds the same key.
            OSError: The change could not be written.
        """
        value = clean_key(provider, value)
        extra = clean_detail(provider, detail)
        with self._write_lock, _locked(self.path.with_name(self.path.name + ".lock")):
            entries = _parse(self.path)
            # Checked again here, on what is on disk now: two saves can overlap.
            self.refuse_duplicate(provider, value, entries)
            limit = entries.get(provider, {}).get("limit_usd")
            entries[provider] = {"key": value, "changed_at": _now()}
            if limit is not None:
                entries[provider]["limit_usd"] = limit
            if extra is not None:
                entries[provider]["detail"] = extra
            self._write(entries)
            self._entries = entries

    def remove(self, provider: str) -> bool:
        """Remove a credential and its billing verification.

        Args:
            provider: Provider credential slot to remove.

        Returns:
            Whether a key was removed.

        Raises:
            KeyStoreError: The slot is invalid.
            OSError: The change could not be written.
        """
        if secret_provider(provider) is None:
            raise KeyStoreError("Unknown provider credential slot.")
        with self._write_lock, _locked(self.path.with_name(self.path.name + ".lock")):
            entries = _parse(self.path)
            if entries.pop(provider, None) is None:
                return False
            self._write(entries)
            self._entries = entries
            return True

    def _save(self) -> None:
        """Initialize the private key store under its file lock.

        Raises:
            KeyStoreError: A concurrent writer published an invalid file.
            OSError: The private credential file cannot be created.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(self.path.with_name(self.path.name + ".lock")):
            if self.path.exists():
                self._entries = _parse(self.path)
            else:
                self._write(self._entries)

    def _write(self, entries: dict[str, dict]) -> None:
        """Atomically publish key entries with mode 600 under the caller's file lock.

        Args:
            entries: Complete private key store contents.

        Raises:
            OSError: The file could not be written or replaced.
        """
        body = json.dumps({"version": VERSION, "keys": entries}, indent=2, sort_keys=True).encode()
        fd, tmp = tempfile.mkstemp(prefix=".provider-keys.", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    def _warn_env_ignored(self, settings: Settings) -> None:
        """Log the names of environment keys shadowed by the private store.

        Args:
            settings: Settings whose environment keys are compared with the store.
        """
        stale = [
            p
            for p in PROVIDER_KEY_FIELDS
            if (env := settings.env_key_for(p)) is not None and env != self.get(p)
        ]
        if stale:
            log.warning(
                "%s manages provider keys; .env key(s) ignored for: %s. "
                "Remove them from .env, or set them in the dashboard.",
                self.path.name,
                ", ".join(stale),
            )


@contextlib.contextmanager
def _locked(path: Path):
    """Acquire and release the advisory file lock for credential writers.

    Args:
        path: Sibling lock file for the key store.

    Yields:
        Control while the caller holds the lock.

    Raises:
        OSError: The file could not be opened or locked.
    """
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _parse(path: Path) -> dict[str, dict]:
    """Read and validate a private credential store.

    Args:
        path: Key store to read.

    Returns:
        Active credentials and their billing records.

    Raises:
        KeyStoreError: The key store could not be read or validated.
    """
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        # The JSON error text can quote file content, so only its type is reported.
        raise KeyStoreError(f"{path.name} can't be read ({type(exc).__name__}).") from None
    if not isinstance(raw, dict) or raw.get("version") != VERSION:
        raise KeyStoreError(f'{path.name}: expected an object with "version": {VERSION}.')
    keys = raw.get("keys")
    if not isinstance(keys, dict):
        raise KeyStoreError(f'{path.name}: "keys" must be an object.')
    entries: dict[str, dict] = {}
    for provider, entry in keys.items():
        if secret_provider(provider) is None:
            raise KeyStoreError(f"{path.name}: invalid provider credential slot.")
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
            raise KeyStoreError(f"{path.name}: '{provider}' needs a string \"key\".")
        try:
            value = clean_key(provider, entry["key"])
            detail = entry.get("detail")
            detail = clean_detail(provider, detail if isinstance(detail, str) else "")
        except KeyStoreError as exc:
            raise KeyStoreError(f"{path.name}: '{provider}': {exc}") from None
        changed = entry.get("changed_at")
        entries[provider] = {
            "key": value,
            "changed_at": changed if isinstance(changed, str) else "",
            "verified_free": _parse_verifications(entry.get("verified_free", {})),
        }
        if detail is not None:
            entries[provider]["detail"] = detail
        # Files from before the Free checkbox: a confirmed key was already free.
        entries[provider]["free"] = entry.get("free") is True or (
            "free" not in entry and bool(entries[provider]["verified_free"])
        )
        if "limit_usd" in entry:
            limit = entry["limit_usd"]
            # Refuse the file instead of dropping a limit that was meant to hold spending back.
            if (
                isinstance(limit, bool)
                or not isinstance(limit, int | float)
                or not 0 <= limit <= MAX_KEY_LIMIT_USD
            ):
                raise KeyStoreError(
                    f"{path.name}: '{provider}': limit_usd must be from 0 to {MAX_KEY_LIMIT_USD}."
                )
            entries[provider]["limit_usd"] = float(limit)
    return entries


def _proof(key: str, models: list[str]) -> dict:
    """Build a time-limited zero-overage confirmation for one key and its exact models.

    Args:
        key: Credential the operator checked.
        models: Exact free models it covers.

    Returns:
        The record stored under `verified_free`.
    """
    return {
        "expires_at": (datetime.now(UTC) + timedelta(days=FREE_VERIFICATION_DAYS)).isoformat(),
        "models": sorted(set(models)),
        "credential_identity": hashlib.sha256(key.encode()).hexdigest(),
    }


def _parse_verifications(raw: object) -> dict:
    """Validate stored billing evidence without exposing file contents.

    Args:
        raw: Verification mapping associated with one stored key.

    Returns:
        Profiles with valid evidence shape. Invalid entries fail closed.
    """
    if not isinstance(raw, dict):
        return {}
    verified = {}
    for name, proof in raw.items():
        if not isinstance(proof, dict):
            continue
        expires = proof.get("expires_at")
        models = proof.get("models")
        if (
            not isinstance(expires, str)
            or not isinstance(models, list)
            or not all(isinstance(model, str) for model in models)
        ):
            continue
        try:
            cutoff = datetime.fromisoformat(expires)
        except ValueError:
            continue
        if cutoff.tzinfo is not None:
            verified[name] = proof
    return verified
