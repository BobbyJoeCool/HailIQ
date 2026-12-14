"""`hailiq-backup`: copy the request log to data/backups/, check the copy, keep the newest 14.

Nightly on Voyager (safe while HailIQ is running):
    docker compose exec -T hailiq hailiq-backup

Restore (stop HailIQ first, so nothing writes during the restore):
    docker compose stop hailiq
    docker compose run --rm --no-deps hailiq hailiq-backup --restore data/backups/hailiq-<date>.db
    docker compose start hailiq
"""

import argparse
import re
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

from .config import get_settings
from .notify import notify

KEEP = 14
_NAME = re.compile(r"^hailiq-\d{4}-\d{2}-\d{2}\.db$")


class BackupError(Exception):
    pass


def _check(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conn.execute("SELECT COUNT(*) FROM requests").fetchone()
    except sqlite3.Error as exc:
        raise BackupError(f"{path.name} is not a readable HailIQ log: {exc}") from exc
    finally:
        conn.close()
    if result != "ok":
        raise BackupError(f"{path.name} failed its integrity check: {result}")


def _copy(src: Path, dst: Path) -> None:
    source = sqlite3.connect(src)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)  # online backup: consistent even while HailIQ writes
    finally:
        target.close()
        source.close()


def backup(db_path: Path, backup_dir: Path, keep: int = KEEP, today: str | None = None) -> Path:
    """Write backup_dir/hailiq-<today>.db, check it, and delete all but the newest `keep`."""
    if not db_path.exists():
        raise BackupError(f"No request log at {db_path}")
    today = today or datetime.now(UTC).strftime("%Y-%m-%d")
    backup_dir.mkdir(parents=True, exist_ok=True)
    final = backup_dir / f"hailiq-{today}.db"
    partial = final.with_suffix(".db.partial")
    partial.unlink(missing_ok=True)
    _copy(db_path, partial)
    _check(partial)
    partial.replace(final)
    for old in sorted(p for p in backup_dir.iterdir() if _NAME.match(p.name))[:-keep]:
        old.unlink()
    return final


def restore(backup_path: Path, db_path: Path) -> None:
    """Replace the request log with a checked backup. HailIQ must be stopped."""
    if not backup_path.exists():
        raise BackupError(f"No backup at {backup_path}")
    _check(backup_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    _copy(backup_path, db_path)
    _check(db_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--keep", type=int, default=KEEP, help="backups to keep (default 14)")
    parser.add_argument("--restore", type=Path, metavar="BACKUP", help="restore this backup")
    args = parser.parse_args(argv)
    if args.keep < 1:
        parser.error("--keep must be at least 1")
    settings = get_settings()
    db_path = settings.hailiq_db_path
    try:
        if args.restore:
            restore(args.restore, db_path)
            print(f"Restored {args.restore} into {db_path}. Start HailIQ again.")
        else:
            path = backup(db_path, settings.data_dir / "backups", args.keep)
            print(f"Backed up to {path} ({path.stat().st_size} bytes).")
    except (BackupError, sqlite3.Error, OSError) as exc:
        if args.restore:
            print(f"Restore failed: {exc}", file=sys.stderr)
        else:
            notify(settings, "HailIQ backup failed", str(exc), urgent=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
