"""Weekly model report on the dashboard: overview, full page, older and damaged reports."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from tests.test_admin import dash, sign_in  # noqa: F401 - dash is a fixture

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
