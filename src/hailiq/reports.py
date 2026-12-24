"""Read the newest weekly model report from the data directory for the admin dashboard.

`hailiq-watch-models` runs in its own container and writes two files per run:
`models-<date>.md`, the full text, and `models-<date>.json`, the results the dashboard lays
out. Both are read on each page view, so a new report shows without a restart.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

# The check runs every Monday; a day's grace before calling it late.
OVERDUE_DAYS = 8

_REPORT_NAME = re.compile(r"^models-(\d{4}-\d{2}-\d{2})\.md$")


@dataclass(frozen=True)
class Results:
    """Hold one run's outcomes as the dashboard shows them.

    Attributes:
        finished: When the run ended, in UTC.
        checked: Number of configured free models probed.
        failing: Models that need attention, paired with the safe failure reason.
        gone: Models confirmed retired at their provider, paired with their aliases.
        new: Number of newly listed models.
        by_hand: Paid models missing from their provider's list, which are never probed.
        unchecked: Providers whose model list could not be read, paired with the reason.
        temporary: Models that were only busy, erroring or slow, paired with the reason.
    """

    finished: str
    checked: int
    failing: list[tuple[str, str]]
    gone: list[tuple[str, str]]
    new: int
    by_hand: list[str]
    unchecked: list[tuple[str, str]]
    temporary: list[tuple[str, str]]

    @property
    def problems(self) -> bool:
        """Check whether the run found something to act on, as the ntfy alert does.

        Returns:
            Whether a model is down or was confirmed gone.
        """
        return bool(self.failing or self.gone)


@dataclass(frozen=True)
class ModelReport:
    """Pair the newest report's text with its results.

    Attributes:
        date: UTC date in the report's file name.
        text: Full Markdown report.
        results: Structured outcomes, or None for a report without a readable results file.
        overdue: Whether the weekly check has missed its next run.
    """

    date: str
    text: str
    results: Results | None
    overdue: bool


def _results(path: Path) -> Results | None:
    """Read a run's structured outcomes.

    Args:
        path: The report's JSON file.

    Returns:
        The outcomes, or None if the file is missing or damaged.
    """
    try:
        data = json.loads(path.read_text())
        return Results(
            finished=str(data["finished"]),
            checked=int(data["checked"]),
            failing=[(str(f["model"]), str(f["reason"])) for f in data["failing"]],
            gone=[(str(g["model"]), ", ".join(g["aliases"])) for g in data["gone"]],
            new=len(data["new"]),
            by_hand=[str(m) for m in data["by_hand"]],
            unchecked=[(str(p), str(why)) for p, why in data["unchecked"].items()],
            # Reports from before this key counted every failure as failing.
            temporary=[(str(f["model"]), str(f["reason"])) for f in data.get("temporary", [])],
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def latest(data_dir: Path, today: date | None = None) -> ModelReport | None:
    """Find and read the newest model report.

    Args:
        data_dir: Gateway data directory holding `reports/`.
        today: Current UTC date, or None to read the clock.

    Returns:
        The newest readable report, or None when the check has not written one.
    """
    today = today or datetime.now(UTC).date()
    try:
        names = sorted((p.name for p in (data_dir / "reports").iterdir()), reverse=True)
    except OSError:
        return None
    for name in names:
        match = _REPORT_NAME.match(name)
        if not match:
            continue
        path = data_dir / "reports" / name
        try:
            day = date.fromisoformat(match[1])
            text = path.read_text()
        except (OSError, ValueError):
            continue
        return ModelReport(
            date=match[1],
            text=text,
            results=_results(path.with_suffix(".json")),
            overdue=(today - day).days > OVERDUE_DAYS,
        )
    return None
