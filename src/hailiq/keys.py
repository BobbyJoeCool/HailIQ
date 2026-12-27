"""`hailiq-new-key <app>`: mint an app key, store only its hash in apps.yaml, print the key once.

`hailiq-new-key --admin` prints a new admin key for /usage. It is not stored anywhere:
put it in .env as HAILIQ_ADMIN_KEY and restart HailIQ.
"""

import argparse
import contextlib
import fcntl
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

import yaml

from .apps import hash_key, parse_registry
from .catalog import load_yaml
from .config import get_settings

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def new_key() -> str:
    """Generate a random bearer key for an app.

    Returns:
        The raw app key to display once.
    """
    return "hq_" + secrets.token_urlsafe(24)  # 32 random URL-safe characters


def new_admin_key() -> str:
    """Generate a random bearer key for gateway administration.

    Returns:
        The raw admin key to place in settings.
    """
    return "hqa_" + secrets.token_urlsafe(32)  # 43 random URL-safe characters


@contextlib.contextmanager
def _locked(path: Path):
    """Lock a sibling file so writers serialize across atomic registry replacements.

    Args:
        path: App registry path.

    Yields:
        The current registry text, or an empty string for a new registry.

    Raises:
        OSError: The directory, lock or existing registry cannot be accessed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR, 0o600), "r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            current = path.read_text()
        except FileNotFoundError:
            current = ""
        yield current


def _publish(path: Path, text: str) -> None:
    """Write and atomically replace the app registry while the writer lock is held.

    Args:
        path: Destination registry in a writable directory.
        text: Complete, validated YAML.

    Raises:
        PermissionError: The directory does not allow atomic replacement.
        OSError: The temporary file could not be written or published.
    """
    try:
        fd, tmp = tempfile.mkstemp(prefix=".apps-", suffix=".yaml", dir=path.parent)
    except PermissionError as exc:
        raise PermissionError("The app registry directory must allow atomic replacement.") from exc
    try:
        with os.fdopen(fd, "w") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def update_apps(path: Path, change) -> None:
    """Lock the app registry, apply an edit, validate the result and atomically publish the YAML.

    Args:
        path: Path to the active apps.yaml file
        change: Callback that mutates the existing app map while the lock is held.

    Raises:
        ValueError: The original or edited registry is invalid.
        OSError: The registry cannot be read, locked or replaced.
    """
    with _locked(path) as current:
        data = (load_yaml(current) if current.strip() else None) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} is not a valid apps file; fix it by hand first.")
        apps = data.get("apps") or {}
        if not isinstance(apps, dict):
            raise ValueError(f"{path} is not a valid apps file; fix it by hand first.")
        data["apps"] = apps
        change(apps)
        text = yaml.safe_dump(data, sort_keys=False)
        parse_registry(load_yaml(text))  # never publish a file the gateway would reject
        _publish(path, text)


def check_name(name: str) -> str:
    """Validate a new app's registry name.

    Args:
        name: Proposed application identifier.

    Returns:
        The app name after validation.

    Raises:
        ValueError: The name has unsupported characters or length.
    """
    if not NAME.match(name):
        raise ValueError("App name must be lowercase letters, digits, '-' or '_' (max 40).")
    return name


def add_app(path: Path, name: str, rotate: bool = False, settings: dict | None = None) -> str:
    """Create an app or rotate its credential and store only the key digest in YAML.

    Args:
        path: Registry file to update
        name: App identifier to create or rotate
        rotate: Whether to replace an existing app's key
        settings: Optional policy values for a new app.

    Returns:
        The new raw app key for one-time display.

    Raises:
        ValueError: The name, requested operation or resulting registry is invalid.
        OSError: The registry cannot be read, locked or replaced.
    """
    check_name(name)
    key = new_key()

    def change(apps: dict) -> None:
        """Apply the requested key digest and any new-app defaults to the registry map.

        Args:
            apps: App entries being edited in place.

        Raises:
            ValueError: The app already exists or rotation targets an unknown app.
        """
        if name in apps and not rotate:
            raise ValueError(f"App '{name}' already exists. Use --rotate to replace its key.")
        if rotate and name not in apps:
            raise ValueError(f"No app named '{name}'.")
        entry = apps.get(name) or {}
        entry["key_sha256"] = hash_key(key)
        entry.setdefault("enabled", True)
        entry.setdefault("default_mode", "free")
        entry.setdefault("default_privacy", "no-train")
        entry.setdefault("paid_allowed", False)
        if settings and not rotate:
            _apply(entry, settings)
        apps[name] = entry

    update_apps(path, change)
    return key


SETTINGS = (
    "enabled",
    "default_mode",
    "default_privacy",
    "paid_allowed",
    "min_privacy",
    "monthly_budget_usd",
    "counts_toward_total",
)
OPTIONAL_SETTINGS = ("min_privacy", "monthly_budget_usd")  # None takes these out of the file


def _apply(entry: dict, settings: dict) -> None:
    """Set supplied policy values on an existing application entry.

    Args:
        entry: App mapping to mutate
        settings: Policy changes to apply.

    Raises:
        ValueError: A policy field is unknown.
    """
    for field, value in settings.items():
        if field not in SETTINGS:
            raise ValueError(f"Unknown app setting '{field}'.")
        if field in OPTIONAL_SETTINGS and value is None:
            entry.pop(field, None)
        else:
            entry[field] = value


def edit_app(path: Path, name: str, settings: dict) -> None:
    """Update an app's policy settings and atomically replace the validated registry.

    Args:
        path: Registry file to update
        name: Existing app to edit
        settings: Policy changes to validate and persist.

    Raises:
        ValueError: The app or requested policy is invalid.
        OSError: The registry cannot be read, locked or replaced.
    """

    def change(apps: dict) -> None:
        """Apply the supplied settings to the selected entry.

        Args:
            apps: App entries being edited in place.

        Raises:
            ValueError: The named app does not exist.
        """
        if name not in apps:
            raise ValueError(f"No app named '{name}'.")
        _apply(apps[name], settings)

    update_apps(path, change)


def main(argv: list[str] | None = None) -> int:
    """Run the key generation command, writing app digests to YAML and printing a raw key once.

    Args:
        argv: Command-line arguments, or None to use the current process arguments.

    Returns:
        The process exit status.

    Raises:
        SystemExit: The arguments are invalid or request CLI help.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", nargs="?", help="app name, e.g. localdeviq")
    parser.add_argument("--rotate", action="store_true", help="replace an existing app's key")
    parser.add_argument("--file", type=Path, help="apps.yaml path (default: from settings)")
    parser.add_argument(
        "--admin", action="store_true", help="print a new admin key for /usage (not stored)"
    )
    args = parser.parse_args(argv)
    if args.admin:
        if args.app or args.rotate or args.file:
            parser.error("--admin takes no app name, --rotate or --file")
        print(f"Admin key (shown once, stored nowhere):\n\n  {new_admin_key()}\n")
        print("Put it in .env as HAILIQ_ADMIN_KEY=..., then: docker compose up -d")
        return 0
    if not args.app:
        parser.error("give an app name, or --admin")
    try:
        path = args.file or get_settings().apps_file
        key = add_app(path, args.app, args.rotate)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Key for '{args.app}' (shown once; only its hash is stored in {path}):\n\n  {key}\n")
    print("Defaults: mode free, privacy no-train, paid not allowed. Edit apps.yaml to change them.")
    print("Load it without a restart: docker compose kill -s HUP hailiq")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
