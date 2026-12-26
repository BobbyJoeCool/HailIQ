"""deploy/push-models.sh against a fake server: a local folder and a stub docker."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
EXAMPLE = REPO / "config" / "models.example.yaml"

# Stand-ins for the real commands. ssh runs its command in the fake home, as sshd would.
STUBS = {
    "uv": '#!/bin/bash\nshift 3\nexec "$PYTHON" "$@"\n',
    "scp": '#!/bin/bash\ncp "$2" "$SERVER/${3#*:}"\n',
    "ssh": '#!/bin/bash\n[ "$1" = testhost ] || exit 9\nshift\ncd "$SERVER" && exec bash -c "$*"\n',
    "flock": "#!/bin/bash\nexit 0\n",  # not on macOS
    "sleep": "#!/bin/bash\nexit 0\n",  # the script waits up to 10 s for a reload
    # run refuses a file others can't read, like the container's own user would.
    # exec is for a running HailIQ, run for a stopped one. The last two arguments are the check
    # and the file, and the config folder is /app/config in the container.
    "docker": """#!/bin/bash
echo "$2" >> "$SERVER/docker-calls"
case $2 in
  run|exec)
    [ "$2" = "$([ -n "$RUNNING" ] && echo exec || echo run)" ] || exit 8
    file=${@: -1}
    file=${file/#\\/app/$SERVER/hailiq}
    [ -n "$(find "$file" -perm -004)" ] || { echo "Permission denied" >&2; exit 1; }
    exec "$PYTHON" -c "${@: -2:1}" "$file" ;;
  ps) [ -z "$PS_FAILS" ] || { echo "no Docker" >&2; exit 1; }; echo "$RUNNING" ;;
  kill)
    [ -z "$RELOADS" ] || echo "Config reloaded: 3 aliases, 1 apps, models.yaml $(
      sha256sum "$SERVER/hailiq/config/models.yaml" | cut -c1-16)" >> "$SERVER/log" ;;
  logs) cat "$SERVER/log" ;;
esac
""",
}


@pytest.fixture
def push(tmp_path):
    """Set up a fake server with an old catalog.

    Args:
        tmp_path: Temporary test directory.

    Returns:
        A function that runs the script on a file and returns the finished process.
    """
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, text in STUBS.items():
        (commands / name).write_text(text)
        (commands / name).chmod(0o755)
    config = tmp_path / "server" / "hailiq" / "config"
    config.mkdir(parents=True)
    (config / "models.yaml").write_text("old")
    # A reload of another catalog, logged in the same second: never proof that this push worked.
    (tmp_path / "server" / "log").write_text(
        "Config reloaded: 1 aliases, 1 apps, models.yaml 0123\n"
    )

    def run(file: Path, reloads: bool = True, running: bool = True, ps_fails: bool = False):
        """Run the script.

        Args:
            file: Catalog to send.
            reloads: Whether HailIQ loads its new config when told to.
            running: Whether HailIQ is up.
            ps_fails: Whether Docker can't say if HailIQ is up.

        Returns:
            The finished process, with its output as text.
        """
        env = os.environ | {
            "PATH": f"{commands}:{os.environ['PATH']}",
            "PYTHON": sys.executable,
            "SERVER": str(tmp_path / "server"),
            "HAILIQ_HOST": "testhost",
            "RELOADS": "yes" if reloads else "",
            "RUNNING": "a-container-id" if running else "",
            "PS_FAILS": "yes" if ps_fails else "",
        }
        script = REPO / "deploy" / "push-models.sh"
        return subprocess.run(  # noqa: S603 - our own script, on a test file
            [script, file], env=env, capture_output=True, text=True, timeout=60
        )

    run.config = config
    return run


def test_push_swaps_the_catalog_and_keeps_the_old_one(push, tmp_path):
    """Install a valid catalog, readable by the container, and reload.

    Args:
        push: Runs the script against the fake server.
        tmp_path: Temporary test directory.
    """
    private = tmp_path / "models.yaml"
    private.write_text(EXAMPLE.read_text())
    private.chmod(0o600)  # the container must still be able to read it
    done = push(private)
    assert done.returncode == 0, done.stderr
    assert "HailIQ loaded the new catalog" in done.stdout
    new = push.config / "models.yaml"
    assert new.read_text() == EXAMPLE.read_text()
    assert new.stat().st_mode & 0o777 == 0o644
    assert (push.config / "models.yaml.previous").read_text() == "old"
    assert not list(push.config.glob("*.new-*"))


def test_push_refuses_a_bad_catalog(push, tmp_path):
    """Leave the server alone when the file has a mistake.

    Args:
        push: Runs the script against the fake server.
        tmp_path: Temporary test directory.
    """
    bad = tmp_path / "bad.yaml"
    bad.write_text("aliases: {}")
    done = push(bad)
    assert done.returncode != 0 and "no aliases defined" in done.stderr
    assert (push.config / "models.yaml").read_text() == "old"
    assert not (push.config.parent.parent / "docker-calls").exists()


def test_push_reports_a_reload_that_failed(push):
    """Fail loudly when HailIQ keeps its old config, and leave the old file to go back to.

    Args:
        push: Runs the script against the fake server.
    """
    done = push(EXAMPLE, reloads=False)
    assert done.returncode == 1 and "did not confirm" in done.stderr
    assert (push.config / "models.yaml.previous").read_text() == "old"


def test_push_installs_the_catalog_when_hailiq_is_down(push):
    """Put a catalog back on a server whose HailIQ can't start without one.

    Args:
        push: Runs the script against the fake server.
    """
    (push.config / "models.yaml").unlink()
    done = push(EXAMPLE, running=False)
    assert done.returncode == 0 and "isn't running" in done.stdout
    assert (push.config / "models.yaml").read_text() == EXAMPLE.read_text()


def test_push_stops_when_docker_cannot_say_if_hailiq_is_up(push):
    """Never take a failed status check for a stopped HailIQ.

    Args:
        push: Runs the script against the fake server.
    """
    done = push(EXAMPLE, ps_fails=True)
    assert done.returncode != 0 and "in place" not in done.stdout
    assert (push.config / "models.yaml").read_text() == "old"


def test_push_ignores_the_confirmation_of_an_earlier_push(push):
    """Fail a repeat push whose own reload failed, though the log shows this catalog loading.

    Args:
        push: Runs the script against the fake server.
    """
    assert push(EXAMPLE).returncode == 0  # the fake log keeps this one's confirmation
    done = push(EXAMPLE, reloads=False)
    assert done.returncode == 1 and "did not confirm" in done.stderr


def test_retry_keeps_the_last_catalog_that_worked(push, tmp_path):
    """Keep the rollback copy until HailIQ has loaded what would replace it.

    Args:
        push: Runs the script against the fake server.
        tmp_path: Temporary test directory.
    """
    previous = push.config / "models.yaml.previous"
    assert push(EXAMPLE, reloads=False).returncode == 1
    assert push(EXAMPLE, reloads=False).returncode == 1
    assert previous.read_text() == "old"
    # HailIQ is restarted and loads it after all, so now it is the one to go back to.
    digest = hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()[:16]
    with (tmp_path / "server" / "log").open("a") as log:
        log.write(f"Config loaded: models.yaml {digest}\n")
    newer = tmp_path / "newer.yaml"
    newer.write_text(EXAMPLE.read_text() + "# newer\n")
    assert push(newer).returncode == 0
    assert previous.read_text() == EXAMPLE.read_text()
    assert not (push.config / "models.yaml.unconfirmed").exists()
