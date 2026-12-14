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


def _json(response: httpx.Response) -> dict | None:
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def check(
    base_url: str, admin_key: str | None, threshold: float, client: httpx.Client
) -> tuple[list[str], list[str]]:
    """Return (problems, summary lines). Any reply that isn't what HailIQ sends is a problem."""
    problems: list[str] = []
    summary: list[str] = []
    try:
        r = client.get(f"{base_url}/health")
    except httpx.HTTPError as exc:
        return [f"HailIQ is not answering at {base_url} ({type(exc).__name__})."], summary
    health = _json(r)
    if health is None:
        return [f"/health returned {r.status_code} without HailIQ's JSON."], summary
    if r.status_code != 200 or health.get("status") != "ok":
        problems.append(
            f"/health returned {r.status_code}: status {health.get('status')}, "
            f"db {health.get('db')}."
        )
    elif health.get("ready") is not True:
        problems.append(
            "HailIQ is up but can't serve chat: "
            f"{health.get('apps_enabled', '?')} apps enabled, "
            f"{health.get('aliases_available', '?')} of {health.get('aliases_total', '?')} "
            "aliases have a usable model (keys set, not cooling down)."
        )
    else:
        cooling = health.get("cooldowns") or {}
        summary.append(
            f"Up and ready, version {health.get('version')}. Cooling down: "
            f"{cooling.get('models', 0)} models, {cooling.get('providers', 0)} providers."
        )

    if not admin_key:
        problems.append(
            "Spend is not being checked: HAILIQ_ADMIN_KEY is not set "
            "(or run with --no-spend-check)."
        )
        return problems, summary
    try:
        u = client.get(f"{base_url}/usage", headers={"Authorization": f"Bearer {admin_key}"})
    except httpx.HTTPError as exc:
        problems.append(f"/usage did not answer ({type(exc).__name__}).")
        return problems, summary
    if u.status_code != 200:
        problems.append(f"/usage returned {u.status_code}: check HAILIQ_ADMIN_KEY.")
        return problems, summary
    usage = _json(u)
    try:
        month = usage["month"]
        spend, cap, percent = month["spend_usd"], month["cap_usd"], month["percent_of_cap"]
        totals = usage["totals"]
        requests, errors = totals["requests"], totals["errors"]
        busiest = list(usage.get("exhausted") or [])[:3]
    except (KeyError, TypeError):
        problems.append("/usage answered without the expected fields.")
        return problems, summary
    line = f"Paid spend this month: ${spend:.2f} of the ${cap:.2f} cap"
    if percent is not None:
        line += f" ({percent:.0f}%)"
    if percent is not None and percent >= threshold:
        problems.append(line + f", at or above the {threshold:.0f}% alert line.")
    else:
        summary.append(line + ".")
    summary.append(f"This month: {requests} requests, {errors} errors.")
    if busiest:
        summary.append(
            "Most often busy or out of quota: "
            + ", ".join(f"{b.get('model')} ({b.get('count')})" for b in busiest)
            + "."
        )
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    """Exit 0 all good, 1 a problem was found, 2 the alert could not be delivered."""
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
    parser.add_argument(
        "--no-spend-check", action="store_true", help="don't check spend (no admin key)"
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    base_url = (args.url or f"http://{settings.hailiq_bind}:8080").rstrip("/")
    admin = settings.hailiq_admin_key.get_secret_value() if settings.hailiq_admin_key else None
    with httpx.Client(timeout=15) as client:
        problems, summary = check(base_url, admin, args.spend_alert_percent, client)
    if args.no_spend_check:
        problems = [p for p in problems if not p.startswith("Spend is not being checked")]
    configured = bool((settings.hailiq_ntfy_url or "").strip())
    if problems:
        sent = notify(
            settings, "HailIQ needs attention", "\n".join(problems + summary), urgent=True
        )
    elif args.always:
        sent = notify(settings, "HailIQ weekly check: all good", "\n".join(summary))
    else:
        print("\n".join(summary))
        return 0
    if configured and not sent:
        print("The alert could not be delivered to ntfy.", file=sys.stderr)
        return 2
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
