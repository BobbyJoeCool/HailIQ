"""`hailiq-check-models`: send a tiny request to every model in models.yaml and report which work.

Run it on Voyager after editing models.yaml: docker compose exec hailiq hailiq-check-models
Paid models are skipped unless you pass --include-paid (they cost a fraction of a cent each).
"""

import argparse
import asyncio
import time

from . import providers
from .catalog import load_catalog
from .config import get_settings

PROBE = [{"role": "user", "content": "Reply with the single word OK."}]


async def _check(entry, settings, timeout_s):
    key = settings.key_for(entry.provider)
    if not key:
        return "no key in .env", 0
    t0 = time.monotonic()
    try:
        await providers.complete(entry, PROBE, {"max_tokens": 200}, key, timeout_s)
    except Exception as exc:  # noqa: BLE001
        failure = providers.classify(exc, entry)
        return f"FAIL {failure.outcome}: {failure.reason}", int((time.monotonic() - t0) * 1000)
    return "ok", int((time.monotonic() - t0) * 1000)


async def _main(include_paid: bool, alias: str | None) -> int:
    settings = get_settings()
    catalog = load_catalog(settings.models_file)
    entries = list(dict.fromkeys(catalog.aliases[alias])) if alias else catalog.models()
    entries = [e for e in entries if include_paid or e.tier == "free"]
    results = await asyncio.gather(
        *(_check(e, settings, min(catalog.request_timeout_seconds, 30)) for e in entries)
    )
    width = max(len(e.model) for e in entries)
    failures = 0
    for entry, (result, ms) in zip(entries, results, strict=True):
        failures += not result.startswith("ok")
        print(f"{entry.model:<{width}}  {entry.tier:<4}  {entry.data:<9}  {ms:>6} ms  {result}")
    print(f"\n{len(entries) - failures}/{len(entries)} models answered.")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-paid", action="store_true", help="also probe paid models")
    parser.add_argument("--alias", help="only check the models behind one alias")
    args = parser.parse_args(argv)
    return asyncio.run(_main(args.include_paid, args.alias))


if __name__ == "__main__":
    raise SystemExit(main())
