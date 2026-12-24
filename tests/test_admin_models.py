"""Weekly model report on the dashboard: overview, full page, older and damaged reports."""

import json
import subprocess
import threading
from datetime import UTC, datetime, timedelta

import pytest

from hailiq import modelcheck
from hailiq.modelcheck import ModelCheck
from tests.test_admin import SAME, csrf_of, dash, sign_in  # noqa: F401 - dash is a fixture

TODAY = datetime.now(UTC).date()
RESULTS = {
    "finished": f"{TODAY} 14:30",
    "checked": 15,
    "failing": [{"model": "gemini/flash", "reason": "FAIL <b>503</b> high demand"}],
    "gone": [{"model": "openrouter/old:free", "aliases": ["fast", "agent"]}],
    "new": ["groq/new-a", "groq/new-b"],
    "by_hand": ["openai/gpt-latest"],
    "unchecked": {"mistral": "HTTP 401"},
}


@pytest.fixture
def write(settings):
    """Provide a writer for report files in the isolated data directory.

    Args:
        settings: Isolated gateway settings and temporary data paths.

    Returns:
        A function that writes one dated report and its optional results.
    """

    def _write(day, results=None, text="# HailIQ model report"):
        """Write a report as the weekly job would.

        Args:
            day: Date in the file name.
            results: JSON results, raw text for a damaged file, or None for no file.
            text: Markdown report text.
        """
        folder = settings.data_dir / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"models-{day}.md").write_text(text)
        if results is not None:
            raw = results if isinstance(results, str) else json.dumps(results)
            (folder / f"models-{day}.json").write_text(raw)

    return _write


def test_models_page_needs_a_session(dash):  # noqa: F811
    """Redirect signed-out visitors to the login page.

    Args:
        dash: Dashboard client.
    """
    r = dash.get("/admin/models")
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"


def test_no_report_yet(dash):  # noqa: F811
    """Explain the empty state on both pages before the first run.

    Args:
        dash: Dashboard client.
    """
    sign_in(dash)
    for path in ("/admin", "/admin/models"):
        assert "No report yet" in dash.get(path).text


def test_new_report_shows_without_a_restart(dash, write):  # noqa: F811
    """Show each run's outcome as soon as its files exist, with provider text escaped.

    Args:
        dash: Dashboard client.
        write: Report writer.
    """
    sign_in(dash)
    write(TODAY - timedelta(days=7), {**RESULTS, "failing": [], "gone": []})
    page = dash.get("/admin").text
    assert "All answered" in page and "15 of 15 free models passed" in page

    write(TODAY, RESULTS, text="# Full text <script>")
    page = dash.get("/admin").text
    assert "Needs attention" in page and "14 of 15 free models passed, 1 gone, 2 new" in page
    assert "gemini/flash" in page and "FAIL &lt;b&gt;503&lt;/b&gt; high demand" in page
    assert "openrouter/old:free" in page and "fast, agent" in page
    assert "openai/gpt-latest" in page and "mistral (HTTP 401)" in page
    assert "No new report since" not in page
    assert "# Full text &lt;script&gt;" in dash.get("/admin/models").text


def test_temporary_failures_do_not_need_attention(dash, write):  # noqa: F811
    """Show busy models and why without flagging the run.

    Args:
        dash: Dashboard client.
        write: Report writer.
    """
    sign_in(dash)
    busy = [{"model": "gemini/flash", "reason": "FAIL provider_error: 503 high demand"}]
    write(TODAY, {**RESULTS, "failing": [], "gone": [], "temporary": busy})
    for path in ("/admin", "/admin/models"):
        page = dash.get(path).text
        assert "None down" in page and "Needs attention" not in page
        assert "14 of 15 free models passed, 1 temporarily unavailable, 0 gone" in page
        assert "gemini/flash" in page and "503 high demand" in page


@pytest.mark.parametrize("results", [None, "{broken", "[]", '{"checked": 1}'])
def test_report_without_readable_results_still_shows_its_text(dash, write, results):  # noqa: F811
    """Fall back to the Markdown for reports from before the JSON file, or a damaged one.

    Args:
        dash: Dashboard client.
        write: Report writer.
        results: Missing or damaged JSON results.
    """
    sign_in(dash)
    write(TODAY, results, text="older report text")
    assert f"The report from {TODAY} has no summary" in dash.get("/admin").text
    assert "older report text" in dash.get("/admin/models").text


def test_missed_weekly_run_is_pointed_out(dash, write):  # noqa: F811
    """Warn when the newest report is too old for a weekly job.

    Args:
        dash: Dashboard client.
        write: Report writer.
    """
    sign_in(dash)
    write(TODAY - timedelta(days=9), RESULTS)
    assert f"No new report since {TODAY - timedelta(days=9)}" in dash.get("/admin").text


def press(dash):  # noqa: F811
    """Press "Run model check now" on the Models page.

    Args:
        dash: Signed-in dashboard client.

    Returns:
        The form response.
    """
    token = csrf_of(dash.get("/admin/models").text)
    return dash.post("/admin/models/check", content=f"csrf={token}", headers=SAME)


def finish(check):
    """Wait for the background check to end.

    Args:
        check: Runner whose thread was started.
    """
    for thread in threading.enumerate():
        if thread.name == "model-check":
            thread.join(5)
    assert not check.running


def test_button_runs_one_check_and_shows_its_report(dash, settings, write):  # noqa: F811
    """Start one check, refresh while it runs, then show the new report.

    Args:
        dash: Dashboard client.
        settings: Isolated gateway settings and temporary data paths.
        write: Report writer.
    """
    release, runs = threading.Event(), []

    def run():
        """Write a report once the test releases the check.

        Returns:
            The exit code for a run that found problems.
        """
        runs.append(1)
        release.wait(5)
        write(TODAY, RESULTS)
        return 1

    check = dash.app.state.model_check = ModelCheck(settings.data_dir, run)
    sign_in(dash)
    token = csrf_of(dash.get("/admin/models").text)
    r = press(dash)
    assert r.status_code == 303 and r.headers["location"] == "/admin/models"
    page = dash.get("/admin/models").text
    assert "Checking the models now" in page and 'http-equiv="refresh"' in page
    assert "Run model check now" not in page
    # A second press from a stale page doesn't start another.
    dash.post("/admin/models/check", content=f"csrf={token}", headers=SAME)
    release.set()
    finish(check)
    page = dash.get("/admin/models").text
    assert "14 of 15 free models passed" in page and "Run model check now" in page
    assert 'http-equiv="refresh"' not in page and "didn't finish" not in page
    assert len(runs) == 1
    overview = dash.get("/admin").text
    assert "model_check" in overview and "already_running" in overview


@pytest.mark.parametrize("failure", [None, OSError, subprocess.TimeoutExpired("x", 1)])
def test_check_without_a_new_report_is_a_failure(dash, settings, write, failure):  # noqa: F811
    """Report a crash or timeout, keep the old report and allow another try.

    Args:
        dash: Dashboard client.
        settings: Isolated gateway settings and temporary data paths.
        write: Report writer.
        failure: Exception raised by the run, or None for a crash that exits 1.
    """

    def run():
        """Fail without writing a report.

        Returns:
            The exit code of a crashed process.
        """
        if failure:
            raise failure
        return 1

    write(TODAY, RESULTS)
    check = dash.app.state.model_check = ModelCheck(settings.data_dir, run)
    sign_in(dash)
    press(dash)
    finish(check)
    page = dash.get("/admin/models").text
    assert "check didn&#39;t finish" in page and "14 of 15" in page
    assert "Run model check now" in page


def test_button_needs_a_session_and_the_csrf_token(dash, settings):  # noqa: F811
    """Refuse to start a check without a signed-in dashboard form.

    Args:
        dash: Dashboard client.
        settings: Isolated gateway settings and temporary data paths.
    """
    runs = []
    dash.app.state.model_check = ModelCheck(settings.data_dir, lambda: runs.append(1) or 0)
    r = dash.post("/admin/models/check", content="csrf=x", headers=SAME)
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    sign_in(dash)
    r = dash.post("/admin/models/check", content="csrf=wrong", headers=SAME)
    assert r.status_code == 403 and runs == []


def test_command_is_the_scheduled_job():
    """Check that the child process starts the weekly job's module."""
    done = subprocess.run(  # noqa: S603
        [*modelcheck.COMMAND, "--help"], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0 and "weekly health of configured routes" in done.stdout
