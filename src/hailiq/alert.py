"""`hailiq-alert`: check that HailIQ is up and that paid spend is under 80% of the cap.

Runs from the host on a schedule, in a throwaway container from the same image, so it still
works when the HailIQ container is down:

    docker run --rm --network host --env-file .env hailiq:local hailiq-alert

It sends an alert (ntfy) only when something is wrong. With --always it also sends an
"all good" summary, so a weekly run proves the alerts still arrive.
"""

import argparse
import sys

import httpx

from .config import get_settings
from .notify import notify


def check(
    base_url: str, admin_key: str | None, threshold: float, client: httpx.Client
) -> tuple[list[str], list[str]]:
    """Return (problems, summary lines)."""
    problems: list[str] = []
    summary: list[str] = []
    try:
        r = client.get(f"{base_url}/health")
    except httpx.HTTPError as exc:
        return [f"HailIQ is not answering at {base_url} ({type(exc).__name__})."], summary
    try:
        health = r.json()
    except ValueError:
        health = {}
    if r.status_code != 200 or health.get("status") != "ok":
        problems.append(
            f"/health returned {r.status_code}: status {health.get('status')}, "
            f"db {health.get('db')}."
        )
    else:
        cooling = health.get("cooldowns", {})
        summary.append(
            f"Up, version {health.get('version')}. Cooling down: "
            f"{cooling.get('models', 0)} models, {cooling.get('providers', 0)} providers."
        )

    if not admin_key:
        summary.append("Spend not checked: HAILIQ_ADMIN_KEY is not set.")
        return problems, summary
    try:
        u = client.get(f"{base_url}/usage", headers={"Authorization": f"Bearer {admin_key}"})
    except httpx.HTTPError as exc:
        problems.append(f"/usage did not answer ({type(exc).__name__}).")
        return problems, summary
    if u.status_code != 200:
        problems.append(f"/usage returned {u.status_code}: check HAILIQ_ADMIN_KEY.")
        return problems, summary
    usage = u.json()
    month = usage["month"]
    spend, cap, percent = month["spend_usd"], month["cap_usd"], month["percent_of_cap"]
    line = f"Paid spend this month: ${spend:.2f} of the ${cap:.2f} cap"
    if percent is not None:
        line += f" ({percent:.0f}%)"
    if percent is not None and percent >= threshold:
        problems.append(line + f", at or above the {threshold:.0f}% alert line.")
    else:
        summary.append(line + ".")
    totals = usage["totals"]
    summary.append(f"This month: {totals['requests']} requests, {totals['errors']} errors.")
    busiest = usage.get("exhausted", [])[:3]
    if busiest:
        summary.append(
            "Most often busy or out of quota: "
            + ", ".join(f"{b['model']} ({b['count']})" for b in busiest)
            + "."
        )
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", help="HailIQ base URL (default: http://$HAILIQ_BIND:8080)")
    parser.add_argument(
        "--spend-alert-percent", type=float, default=80.0, help="alert at this %% of the cap"
    )
    parser.add_argument(
        "--always", action="store_true", help="send a summary even when all is well"
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    base_url = (args.url or f"http://{settings.hailiq_bind}:8080").rstrip("/")
    admin = settings.hailiq_admin_key.get_secret_value() if settings.hailiq_admin_key else None
    with httpx.Client(timeout=15) as client:
        problems, summary = check(base_url, admin, args.spend_alert_percent, client)
    if problems:
        notify(settings, "HailIQ needs attention", "\n".join(problems + summary), urgent=True)
        return 1
    if args.always:
        notify(settings, "HailIQ weekly check: all good", "\n".join(summary))
    else:
        print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
