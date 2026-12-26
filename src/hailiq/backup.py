"""`hailiq-backup`: copy the request log and the model catalog to data/backups/.

The log's copy is checked, and the newest 14 of each are kept. The catalog (config/models.yaml)
is included because it isn't in git.

Nightly on Voyager (safe while HailIQ is running):
    docker compose exec -T hailiq hailiq-backup

Restore (stop HailIQ first, so nothing writes during the restore):
    docker compose stop hailiq
    docker compose run --rm --no-deps hailiq hailiq-backup --restore data/backups/hailiq-<date>.db
    docker compose start hailiq
This restores the log only. To restore the catalog, copy models-<date>.yaml back by hand.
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
from .db import Ledger
from .notify import notify

KEEP = 14
_NAME = re.compile(r"^hailiq-\d{4}-\d{2}-\d{2}\.db$")
_MODELS_NAME = re.compile(r"^models-\d{4}-\d{2}-\d{2}\.yaml$")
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
    """Report an invalid snapshot or a backup operation that cannot proceed."""

    pass


def _check(path: Path) -> None:
    """Check SQLite integrity and required request ledger columns.

    Args:
        path: SQLite database or snapshot to validate.

    Raises:
        BackupError: The snapshot is corrupt or does not contain the expected schema.
    """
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
    """Copy a consistent SQLite snapshot with the online backup API.

    Args:
        src: Source SQLite database
        dst: Destination snapshot or live database.

    Raises:
        sqlite3.Error: The read or write fails.
    """
    source = sqlite3.connect(src)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)  # online backup: consistent even while HailIQ writes
    finally:
        target.close()
        source.close()


@contextlib.contextmanager
def _lock(folder: Path):
    """Serialize backup and restore operations with a file lock.

    Args:
        folder: Directory where the backup lock is stored.

    Yields:
        The held lock for the duration of the operation.

    Raises:
        OSError: The backup directory or lock file cannot be opened.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _staging(folder: Path) -> Path:
    """Create a distinct temporary path in the destination directory.

    Args:
        folder: Directory that will contain the published file.

    Returns:
        The staging file path.

    Raises:
        OSError: The temporary file cannot be created.
    """
    fd, name = tempfile.mkstemp(prefix=".hailiq-", suffix=".partial", dir=folder)
    os.close(fd)
    return Path(name)


def backup(db_path: Path, backup_dir: Path, keep: int = KEEP, today: str | None = None) -> Path:
    """Snapshot the live SQLite ledger, validate it and prune older backups.

    Args:
        db_path: Live request ledger
        backup_dir: Directory for published snapshots
        keep: Maximum dated backup files to keep
        today: Optional UTC date stamp for the filename.

    Returns:
        The published backup path.

    Raises:
        BackupError: The source is missing or the snapshot is invalid.
        OSError: The destination cannot be accessed.
        sqlite3.Error: SQLite cannot copy the ledger.
    """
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


def backup_models(
    models_path: Path, backup_dir: Path, keep: int = KEEP, today: str | None = None
) -> Path:
    """Copy the model catalog next to the log backups and prune older copies.

    The file is copied as it is, without checking it: a catalog with a mistake in it is still
    worth keeping.

    Args:
        models_path: The live models.yaml.
        backup_dir: Directory for published copies.
        keep: Maximum dated copies to keep.
        today: Optional UTC date stamp for the filename.

    Returns:
        The published copy's path.

    Raises:
        BackupError: The catalog is missing.
        OSError: A file cannot be read or written.
    """
    if not models_path.exists():
        raise BackupError(f"No model catalog at {models_path}")
    today = today or datetime.now(UTC).strftime("%Y-%m-%d")
    final = backup_dir / f"models-{today}.yaml"
    with _lock(backup_dir):
        partial = _staging(backup_dir)
        try:
            partial.write_bytes(models_path.read_bytes())
            # Staged files are private to the container's user. The catalog holds no keys and is
            # readable on the server anyway, so let the server's own user copy it off the machine.
            partial.chmod(0o644)
            partial.replace(final)
        finally:
            partial.unlink(missing_ok=True)
        for old in sorted(p for p in backup_dir.iterdir() if _MODELS_NAME.match(p.name))[:-keep]:
            old.unlink()
    return final


def restore(backup_path: Path, db_path: Path, backup_dir: Path | None = None) -> Path | None:
    """Restore a checked backup and pause paid work for the current UTC month.

    Args:
        backup_path: Snapshot to restore
        db_path: Inactive live database to replace
        backup_dir: Directory for the optional pre-restore copy.

    Returns:
        The pre-restore snapshot path, or None if there was no existing ledger.

    Raises:
        BackupError: The source is missing or fails validation.
        OSError: The files or directories cannot be accessed.
        sqlite3.Error: SQLite cannot restore or migrate the snapshot.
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
            Ledger(staged).block_paid_after_restore()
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
    """Run the backup or restore command and report failures.

    Args:
        argv: Command-line arguments, or None to use the current process arguments.

    Returns:
        The process exit status.
    """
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
    backup_dir = settings.data_dir / "backups"
    if args.restore:
        try:
            saved = restore(args.restore, db_path, backup_dir)
        except (BackupError, sqlite3.Error, OSError) as exc:
            print(f"Restore failed: {exc}", file=sys.stderr)
            return 1
        print(f"Restored {args.restore} into {db_path}. Start HailIQ again.")
        if saved:
            print(f"The log as it was is saved at {saved}.")
        print(
            "Spend recorded after that backup is no longer counted against the cap: "
            "check the providers' billing pages for this month."
        )
        return 0
    problems = []
    # Each on its own, so trouble with one file never costs the other its nightly copy.
    for copy, source in ((backup, db_path), (backup_models, settings.models_file)):
        try:
            path = copy(source, backup_dir, args.keep)
            print(f"Backed up to {path} ({path.stat().st_size} bytes).")
        except (BackupError, sqlite3.Error, OSError) as exc:
            problems.append(str(exc))
    if problems:
        notify(settings, "HailIQ backup failed", "\n".join(problems), urgent=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
