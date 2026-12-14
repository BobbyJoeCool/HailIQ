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

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def new_key() -> str:
    return "hq_" + secrets.token_urlsafe(24)  # 32 random URL-safe characters


def new_admin_key() -> str:
    return "hqa_" + secrets.token_urlsafe(32)  # 43 random URL-safe characters


@contextlib.contextmanager
def _locked(path: Path):
    """Hold an exclusive lock on apps.yaml. Re-open if another writer replaced the file
    while we waited, so we never edit a copy that is no longer the live one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        handle = path.open("a+")
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            same = os.fstat(handle.fileno()).st_ino == os.stat(path).st_ino
        except FileNotFoundError:
            same = False
        if same:
            break
        handle.close()
    try:
        yield handle
    finally:
        handle.close()


def _publish(path: Path, handle, text: str) -> None:
    """Replace apps.yaml in one step (temp file + rename). If the folder isn't writable
    (only the file is), rewrite it in place under the lock instead."""
    try:
        fd, tmp = tempfile.mkstemp(prefix=".apps-", suffix=".yaml", dir=path.parent)
    except PermissionError:
        handle.seek(0)
        handle.truncate()
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        return
    try:
        with os.fdopen(fd, "w") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp, os.stat(path).st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def add_app(path: Path, name: str, rotate: bool = False) -> str:
    if not _NAME.match(name):
        raise ValueError("App name must be lowercase letters, digits, '-' or '_' (max 40).")
    with _locked(path) as handle:
        handle.seek(0)
        current = handle.read()
        data = (load_yaml(current) if current.strip() else None) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} is not a valid apps file; fix it by hand first.")
        apps = data.get("apps") or {}
        data["apps"] = apps
        if name in apps and not rotate:
            raise ValueError(f"App '{name}' already exists. Use --rotate to replace its key.")
        key = new_key()
        entry = apps.get(name) or {}
        entry["key_sha256"] = hash_key(key)
        entry.setdefault("enabled", True)
        entry.setdefault("default_mode", "free")
        entry.setdefault("default_privacy", "no-train")
        entry.setdefault("paid_allowed", False)
        apps[name] = entry
        text = yaml.safe_dump(data, sort_keys=False)
        parse_registry(load_yaml(text))  # never publish a file the gateway would reject
        _publish(path, handle, text)
    return key


def main(argv: list[str] | None = None) -> int:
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
    path = args.file or get_settings().apps_file
    try:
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
