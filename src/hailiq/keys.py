"""`hailiq-new-key <app>`: mint an app key, store only its hash in apps.yaml, print the key once.

`hailiq-new-key --admin` prints a new admin key for /usage. It is not stored anywhere:
put it in .env as HAILIQ_ADMIN_KEY and restart HailIQ.
"""

import argparse
import re
import secrets
import sys
from pathlib import Path

import yaml

from .apps import hash_key
from .config import get_settings

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def new_key() -> str:
    return "hq_" + secrets.token_urlsafe(24)  # 32 random URL-safe characters


def new_admin_key() -> str:
    return "hqa_" + secrets.token_urlsafe(32)  # 43 random URL-safe characters


def add_app(path: Path, name: str, rotate: bool = False) -> str:
    if not _NAME.match(name):
        raise ValueError("App name must be lowercase letters, digits, '-' or '_' (max 40).")
    data = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    apps = data.setdefault("apps", {}) or {}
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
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
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Key for '{args.app}' (shown once; only its hash is stored in {path}):\n\n  {key}\n")
    print("Defaults: mode free, privacy no-train, paid not allowed. Edit apps.yaml to change them.")
    print("Load it without a restart: docker compose kill -s HUP hailiq")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
