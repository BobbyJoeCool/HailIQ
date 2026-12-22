"""The usage report behind GET /usage and the dashboard's usage page. Metadata only."""

from datetime import UTC, datetime

from .db import month_start_iso, now_iso
from .router import Gateway


async def usage_report(gw: Gateway, start: str | None, now: datetime | None = None) -> dict:
    """Report logged totals and durable paid-budget usage from one ledger snapshot.

    Args:
        gw: Gateway with the request ledger and spending cap.
        start: UTC start of the report window. Defaults to this month.
        now: Optional UTC clock override.

    Returns:
        OpenAI-style usage totals and budget metadata.

    Raises:
        sqlite3.Error: The usage ledger cannot be read.
    """
    now = now or datetime.now(UTC)  # one clock reading for the whole report
    until = now_iso(now)
    month = month_start_iso(now)
    start = start or month
    report = await gw.ledger.usage(start, until, month)
    month_spend = report.pop("month_spend")
    reserved = report.pop("month_reserved")
    budget_used = report.pop("month_budget_used")
    cap = gw.catalog.monthly_paid_cap_usd
    return {
        "object": "usage",
        "since": start,
        "until": until,
        **report,
        "month": {
            "since": month,
            "spend_usd": round(month_spend, 6),
            "reserved_usd": reserved,
            "cap_usd": cap,
            "percent_of_cap": round(100 * budget_used / cap, 1)
            if cap and budget_used is not None
            else None,
            **({"paid_blocked_after_restore": True} if budget_used is None else {}),
        },
    }
