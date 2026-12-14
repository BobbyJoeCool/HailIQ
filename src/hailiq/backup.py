"""`hailiq-backup`: copy the request log to data/backups/, check the copy, keep the newest 14.

Nightly on Voyager (safe while HailIQ is running):
    docker compose exec -T hailiq hailiq-backup

Restore (stop HailIQ first, so nothing writes during the restore):
    docker compose stop hailiq
    docker compose run --rm --no-deps hailiq hailiq-backup --restore data/backups/hailiq-<date>.db
    docker compose start hailiq
"""

import argparse
import contextlib
import fcntl
import os
import re
import sqlite3
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .config import get_settings
from .notify import notify

KEEP = 14
_NAME = re.compile(r"^hailiq-\d{4}-\d{2}-\d{2}\.db$")
# Columns HailIQ writes. A restore must have at least these, or HailIQ would fail later.
REQUIRED = {
    "requests": {
        "id",
        "ts",
        "app",
        "endpoint",
        "alias",
        "mode",
        "privacy",
        "model_used",
        "attempts",
        "prompt_tokens",
        "completion_tokens",
        "latency_ms",
        "status",
        "error",
        "cost_usd",
    },
    "attempts": {"request_id", "model", "outcome", "http_status", "latency_ms"},
}


class BackupError(Exception):
    pass


def _check(path: Path) -> None:
    """Integrity check, plus the tables and columns HailIQ needs."""
    conn = sqlite3.connect(path)
    try:
        result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        for table, needed in REQUIRED.items():
            have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            missing = needed - have
            if missing:
                raise BackupError(
                    f"{path.name} is not a HailIQ log: {table} lacks {', '.join(sorted(missing))}"
                )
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


@contextlib.contextmanager
def _lock(folder: Path):
    """One backup or restore at a time (cron and a manual run can overlap)."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _staging(folder: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=".hailiq-", suffix=".partial", dir=folder)
    os.close(fd)
    return Path(name)


def backup(db_path: Path, backup_dir: Path, keep: int = KEEP, today: str | None = None) -> Path:
    """Write backup_dir/hailiq-<today>.db, check it, and delete all but the newest `keep`."""
    if not db_path.exists():
        raise BackupError(f"No request log at {db_path}")
    today = today or datetime.now(UTC).strftime("%Y-%m-%d")
    final = backup_dir / f"hailiq-{today}.db"
    with _lock(backup_dir):
        partial = _staging(backup_dir)
        try:
            _copy(db_path, partial)
            _check(partial)
            partial.replace(final)
        finally:
            partial.unlink(missing_ok=True)
        for old in sorted(p for p in backup_dir.iterdir() if _NAME.match(p.name))[:-keep]:
            old.unlink()
    return final


def restore(backup_path: Path, db_path: Path, backup_dir: Path | None = None) -> Path | None:
    """Replace the request log with a checked backup. HailIQ must be stopped.

    The backup is checked, then staged next to the log and checked again, before the live
    log is touched. The current log is saved first as pre-restore-<time>.db; returns its path.
    """
    if not backup_path.exists():
        raise BackupError(f"No backup at {backup_path}")
    _check(backup_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = backup_dir or db_path.parent / "backups"
    with _lock(backup_dir):
        staged = _staging(db_path.parent)
        try:
            _copy(backup_path, staged)
            _check(staged)
            saved = None
            if db_path.exists():
                stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
                saved = backup_dir / f"pre-restore-{stamp}.db"
                _copy(db_path, saved)
            _copy(staged, db_path)
            _check(db_path)
        finally:
            staged.unlink(missing_ok=True)
    return saved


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
            saved = restore(args.restore, db_path, settings.data_dir / "backups")
            print(f"Restored {args.restore} into {db_path}. Start HailIQ again.")
            if saved:
                print(f"The log as it was is saved at {saved}.")
            print(
                "Spend recorded after that backup is no longer counted against the cap: "
                "check the providers' billing pages for this month."
            )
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
