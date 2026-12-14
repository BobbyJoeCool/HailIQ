"""The usage report behind GET /usage and the dashboard's usage page. Metadata only."""

from datetime import UTC, datetime

from .db import month_start_iso, now_iso
from .router import Gateway


async def usage_report(gw: Gateway, start: str | None, now: datetime | None = None) -> dict:
    """Totals from `start` (stored UTC form; None = start of this month) until now."""
    now = now or datetime.now(UTC)  # one clock reading for the whole report
    until = now_iso(now)
    month = month_start_iso(now)
    start = start or month
    report = await gw.ledger.usage(start, until, month)
    month_spend = report.pop("month_spend")
    cap = gw.catalog.monthly_paid_cap_usd
    return {
        "object": "usage",
        "since": start,
        "until": until,
        **report,
        "month": {
            "since": month,
            "spend_usd": round(month_spend, 6),
            "reserved_usd": round(gw.spend.reserved, 6),
            "cap_usd": cap,
            "percent_of_cap": round(100 * month_spend / cap, 1) if cap else None,
        },
    }
