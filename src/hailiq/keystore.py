"""Provider keys, kept in data/provider-keys.json (mode 600, owned by the container).

The dashboard edits this file; .env keeps start-up settings and the admin key. On first start
the file doesn't exist yet, so the provider keys in .env are copied into it. From then on the
file is the only source, and a key still in .env is ignored (a warning names the provider).

Key values are never logged, returned by `status()`, or written anywhere but this file.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .config import PROVIDER_KEY_FIELDS

if TYPE_CHECKING:
    from .config import Settings

log = logging.getLogger("hailiq.keystore")

FILENAME = "provider-keys.json"
VERSION = 1
MAX_KEY_LENGTH = 512


class KeyStoreError(ValueError):
    """The keys file is malformed. The message never contains a key value."""


@dataclass(frozen=True)
class KeyStatus:
    provider: str
    is_set: bool
    last4: str | None = None
    changed_at: str | None = None


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_key(provider: str, value: str) -> str:
    """Check a pasted key's shape. Raises KeyStoreError with a message safe to show."""
    if provider not in PROVIDER_KEY_FIELDS:
        raise KeyStoreError(f"Unknown provider '{provider}'.")
    value = value.strip()
    if not value:
        raise KeyStoreError("The key is empty.")
    if len(value) > MAX_KEY_LENGTH:
        raise KeyStoreError(f"The key is longer than {MAX_KEY_LENGTH} characters.")
    if any(ch.isspace() or not ch.isprintable() for ch in value):
        raise KeyStoreError("The key contains spaces or control characters.")
    return value


class KeyStore:
    def __init__(self, path: Path, entries: dict[str, dict[str, str]] | None = None):
        self.path = path
        self._entries: dict[str, dict[str, str]] = entries or {}
        self._write_lock = threading.Lock()

    # --- reading ------------------------------------------------------------

    @classmethod
    def open(cls, path: Path, settings: Settings | None = None) -> KeyStore:
        """Load the file, or create it from .env's keys if it doesn't exist yet."""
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
        """Re-read the file (SIGHUP). Raises KeyStoreError and keeps the old keys if it's bad."""
        self._entries = _parse(self.path)

    def get(self, provider: str) -> str | None:
        entry = self._entries.get(provider)
        return entry["key"] if entry else None

    def status(self) -> list[KeyStatus]:
        """Every known provider, set or not. Shows only the last 4 characters of a key."""
        out = []
        for provider in PROVIDER_KEY_FIELDS:
            entry = self._entries.get(provider)
            if entry:
                key = entry["key"]
                out.append(
                    KeyStatus(
                        provider,
                        True,
                        key[-4:] if len(key) >= 12 else None,
                        entry.get("changed_at"),
                    )
                )
            else:
                out.append(KeyStatus(provider, False))
        return out

    # --- writing ------------------------------------------------------------

    def set(self, provider: str, value: str) -> None:
        value = clean_key(provider, value)
        with self._write_lock:
            entries = dict(self._entries)
            entries[provider] = {"key": value, "changed_at": _now()}
            self._commit(entries)

    def remove(self, provider: str) -> bool:
        if provider not in PROVIDER_KEY_FIELDS:
            raise KeyStoreError(f"Unknown provider '{provider}'.")
        with self._write_lock:
            if provider not in self._entries:
                return False
            entries = {p: e for p, e in self._entries.items() if p != provider}
            self._commit(entries)
            return True

    def _commit(self, entries: dict[str, dict[str, str]]) -> None:
        old = self._entries
        self._entries = entries
        try:
            self._save()
        except BaseException:
            self._entries = old
            raise

    def _save(self) -> None:
        """Write the whole file atomically, mode 600, under a lock file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(
            {"version": VERSION, "keys": self._entries}, indent=2, sort_keys=True
        ).encode()
        lock_path = self.path.with_name(self.path.name + ".lock")
        with _locked(lock_path):
            fd, tmp = tempfile.mkstemp(prefix=".provider-keys.", dir=self.path.parent)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(body)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
                raise

    def _warn_env_ignored(self, settings: Settings) -> None:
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
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _parse(path: Path) -> dict[str, dict[str, str]]:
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
    entries: dict[str, dict[str, str]] = {}
    for provider, entry in keys.items():
        if provider not in PROVIDER_KEY_FIELDS:
            raise KeyStoreError(f"{path.name}: unknown provider '{provider}'.")
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
            raise KeyStoreError(f"{path.name}: '{provider}' needs a string \"key\".")
        try:
            value = clean_key(provider, entry["key"])
        except KeyStoreError as exc:
            raise KeyStoreError(f"{path.name}: '{provider}': {exc}") from None
        changed = entry.get("changed_at")
        entries[provider] = {
            "key": value,
            "changed_at": changed if isinstance(changed, str) else "",
        }
    return entries
