"""SQLite snapshot creation, retention, validation and recovery tests."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from hailiq.backup import BackupError, backup, backup_models, main, restore
from hailiq.db import Ledger, RequestRecord
from hailiq.main import create_app
from tests.conftest import CATALOG, auth


def record(ledger, app="localdeviq"):
    """Write a synthetic request to the live test ledger.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        app: App name assigned to the request.
    """
    ledger._record(
        RequestRecord(
            app=app,
            endpoint="chat",
            alias="fast",
            mode="free",
            privacy="open",
            status="ok",
            model_used="groq/fast-a",
        )
    )


def count(path) -> int:
    """Count stored requests in a fixture snapshot.

    Args:
        path: Path to the backup database.

    Returns:
        The number of request rows in the SQLite file.
    """
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]


def test_backup_copies_the_log(tmp_path, ledger, settings):
    """Create a consistent snapshot of the request ledger.

    Args:
        tmp_path: Temporary test directory.
        ledger: Isolated SQLite ledger used for the test records.
        settings: Isolated gateway settings and temporary data paths.
    """
    record(ledger)
    record(ledger)
    path = backup(settings.hailiq_db_path, tmp_path / "backups", today="2026-12-13")
    assert path.name == "hailiq-2026-12-13.db"
    assert count(path) == 2
    assert not list((tmp_path / "backups").glob("*.partial"))


def test_backup_keeps_the_newest_14(tmp_path, ledger, settings):
    """Prune older dated backups while preserving the latest fourteen.

    Args:
        tmp_path: Temporary test directory.
        ledger: Isolated SQLite ledger used for the test records.
        settings: Isolated gateway settings and temporary data paths.
    """
    record(ledger)
    folder = tmp_path / "backups"
    for day in range(1, 21):
        backup(settings.hailiq_db_path, folder, today=f"2026-12-{day:02d}")
    (folder / "notes.txt").write_text("not a backup")
    backup(settings.hailiq_db_path, folder, today="2026-12-21")
    names = sorted(p.name for p in folder.glob("hailiq-*.db"))
    assert len(names) == 14
    assert names[0] == "hailiq-2026-12-08.db" and names[-1] == "hailiq-2026-12-21.db"
    assert (folder / "notes.txt").exists()


def test_backup_without_a_log_fails(tmp_path):
    """Reject backup when the live SQLite file does not exist.

    Args:
        tmp_path: Temporary test directory.
    """
    with pytest.raises(BackupError, match="No request log"):
        backup(tmp_path / "missing.db", tmp_path / "backups")


def test_restore_brings_back_a_working_gateway(tmp_path, settings, registry, provider):
    """Done when: a backup restores into a working HailIQ.

    Args:
        tmp_path: Temporary test directory.
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        provider: Stub chat provider with a programmable response and call history.
    """
    db = settings.hailiq_db_path
    ledger = Ledger(db)
    record(ledger, app="from-last-night")
    saved = backup(db, tmp_path / "backups", today="2026-12-12")
    record(ledger, app="after-the-backup")

    db.unlink()  # the disk dies
    for extra in ("-wal", "-shm"):
        db.with_name(db.name + extra).unlink(missing_ok=True)
    restore(saved, db)
    assert count(db) == 1

    client = TestClient(create_app(settings, registry, CATALOG, Ledger(db)))
    assert client.get("/health").json()["db"] == "ok"
    r = client.post(
        "/v1/chat/completions",
        headers=auth(),
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    with sqlite3.connect(db) as conn:
        apps = [a for (a,) in conn.execute("SELECT app FROM requests ORDER BY id")]
    assert apps == ["from-last-night", "localdeviq"]


def test_restore_refuses_a_damaged_backup(tmp_path, settings, ledger):
    """Protect the active ledger from replacement with a damaged snapshot.

    Args:
        tmp_path: Temporary test directory.
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    record(ledger)
    bad = tmp_path / "hailiq-2026-12-12.db"
    bad.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(BackupError):
        restore(bad, settings.hailiq_db_path)
    assert count(settings.hailiq_db_path) == 1  # the live log is untouched


def test_restore_refuses_a_missing_backup(tmp_path, settings):
    """Return a restore error when the requested snapshot is absent.

    Args:
        tmp_path: Temporary test directory.
        settings: Isolated gateway settings and temporary data paths.
    """
    with pytest.raises(BackupError, match="No backup"):
        restore(tmp_path / "nope.db", settings.hailiq_db_path)


def test_restore_over_a_live_log_keeps_the_old_one(tmp_path, settings, ledger):
    """Archive the previous database before replacing it with the restored snapshot.

    Args:
        tmp_path: Temporary test directory.
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    db = settings.hailiq_db_path
    record(ledger, app="old")
    saved = backup(db, tmp_path / "backups", today="2026-12-12")
    record(ledger, app="newer-unbacked-spend")
    kept = restore(saved, db, tmp_path / "backups")
    assert count(db) == 1
    assert kept is not None and kept.name.startswith("pre-restore-")
    assert count(kept) == 2  # the newer rows are not lost: they're in the pre-restore copy


def test_restore_refuses_a_database_that_is_not_a_hailiq_log(tmp_path, settings, ledger):
    """Reject a SQLite file that lacks the expected HailIQ schema.

    Args:
        tmp_path: Temporary test directory.
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    record(ledger)
    other = tmp_path / "other.db"
    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE requests (id INTEGER)")  # readable, wrong columns
    with pytest.raises(BackupError, match="lacks"):
        restore(other, settings.hailiq_db_path)
    assert count(settings.hailiq_db_path) == 1


def test_backups_use_their_own_staging_file(tmp_path, settings, ledger):
    """Keep a backup's temporary file distinct from another operation's staging file.

    Args:
        tmp_path: Temporary test directory.
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    record(ledger)
    folder = tmp_path / "backups"
    folder.mkdir()
    stale = folder / "hailiq-2026-12-13.db.partial"  # a crashed run's leftover
    stale.write_text("junk")
    backup(settings.hailiq_db_path, folder, today="2026-12-13")
    assert count(folder / "hailiq-2026-12-13.db") == 1
    assert not list(folder.glob(".hailiq-*.partial"))


def test_backup_copies_the_model_catalog(tmp_path):
    """Copy models.yaml unchanged and keep only the newest copies, apart from the log's.

    Args:
        tmp_path: Temporary test directory.
    """
    models = tmp_path / "models.yaml"
    folder = tmp_path / "backups"
    folder.mkdir()
    (folder / "hailiq-2026-12-01.db").write_text("a log backup")
    for day in range(1, 5):
        models.write_text(f"# day {day}\nnot: [valid")
        path = backup_models(models, folder, keep=2, today=f"2026-12-{day:02d}")
    assert path.read_text() == "# day 4\nnot: [valid"
    assert sorted(p.name for p in folder.iterdir() if p.name != ".lock") == [
        "hailiq-2026-12-01.db",
        "models-2026-12-03.yaml",
        "models-2026-12-04.yaml",
    ]


def test_command_backs_up_each_file_without_the_other(ledger, settings, monkeypatch):
    """Alert when either file is missing, but still back up the other one.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        settings: Isolated gateway settings and temporary data paths.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    alerts = []
    monkeypatch.setattr("hailiq.backup.get_settings", lambda: settings)
    monkeypatch.setattr("hailiq.backup.notify", lambda _s, *args, **kw: alerts.append(args))
    record(ledger)
    folder = settings.data_dir / "backups"

    assert main([]) == 1
    assert len(list(folder.glob("hailiq-*.db"))) == 1
    assert "No model catalog" in alerts[0][1]

    settings.models_file.write_text("aliases: {}")
    assert main([]) == 0
    [copy] = folder.glob("models-*.yaml")
    assert copy.stat().st_mode & 0o777 == 0o644  # the server's user copies it off the machine
    assert len(alerts) == 1

    copy.unlink()
    monkeypatch.setattr(settings, "hailiq_db_path", settings.data_dir / "gone.db")
    assert main([]) == 1
    assert copy.exists() and "No request log" in alerts[1][1]
