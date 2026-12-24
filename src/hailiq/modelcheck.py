"""Run the model check on demand for the dashboard's "Run model check now" button.

The check is the scheduled job itself, `hailiq-watch-models`, in a child process: the same
probes, report files and ntfy message as on Mondays, without sharing the gateway's event loop.
Its output goes to the container log.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("hailiq.modelcheck")

COMMAND = (sys.executable, "-m", "hailiq.watch")
TIMEOUT_SECONDS = 10 * 60
FAILED = (
    "The last check didn't finish, so any report below is from an earlier run. "
    "The server log has the reason."
)


def _run_command() -> int:
    """Run the scheduled job once and wait for it.

    Returns:
        The job's exit code.

    Raises:
        OSError: The process could not start.
        subprocess.TimeoutExpired: The job ran too long and was killed.
    """
    return subprocess.run(COMMAND, timeout=TIMEOUT_SECONDS, check=False).returncode  # noqa: S603


class ModelCheck:
    """Allow one on-demand model check at a time and remember whether the last one worked."""

    def __init__(self, data_dir: Path, run: Callable[[], int] = _run_command):
        """Prepare an idle runner.

        Args:
            data_dir: Gateway data directory holding `reports/`.
            run: Blocking call that performs the check and returns its exit code.
        """
        self._reports = data_dir / "reports"
        self._run = run
        self._lock = threading.Lock()
        self.running = False
        self.error: str | None = None

    def start(self) -> bool:
        """Start a check in the background unless one is already running.

        Returns:
            Whether this call started a check.
        """
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.error = None
        threading.Thread(target=self._work, name="model-check", daemon=True).start()
        return True

    def _written(self) -> int:
        """Find when the newest results file was written.

        Returns:
            The latest modification time in nanoseconds, or 0 without any results.
        """
        return max((p.stat().st_mtime_ns for p in self._reports.glob("models-*.json")), default=0)

    def _work(self) -> None:
        """Run the check and record a failure if it left no new results."""
        error = FAILED
        try:
            before = self._written()
            code = self._run()
            # Exit 1 means "found problems", but a crash exits 1 too: only new results count.
            if self._written() > before:
                error = None
            else:
                log.error("Model check wrote no report (exit code %s)", code)
        except (OSError, subprocess.SubprocessError) as exc:
            log.error("Model check failed: %s", type(exc).__name__)
        finally:
            with self._lock:
                self.error = error
                self.running = False
