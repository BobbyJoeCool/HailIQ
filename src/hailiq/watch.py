"""`hailiq-watch-models`: the weekly model report. It finds problems and suggests changes;
a person makes them. Nothing here edits models.yaml.

Weekly on Voyager:
    docker compose exec -T hailiq hailiq-watch-models

1. Probes every free model in models.yaml (a plain reply, and a tool call for `tools: true`).
2. Asks each provider for the models its key can use, and compares:
   - gone: in models.yaml but no longer listed by the provider
   - new:  listed now but not last week (first run only saves the list)
3. Suggests replacements for gone models (same provider, closest name) and probes the
   suggestions and new models that look free. Paid models are never probed.
4. Writes data/reports/models-<date>.md and sends a short summary to ntfy.

Suggested entries always say `data: may-train`: check the provider's terms before changing it.
"""

import argparse
import asyncio
import difflib
import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from . import check
from .catalog import Catalog, ModelEntry, load_catalog
from .config import PROVIDER_MODEL_LISTS, Settings, get_settings
from .notify import notify

MAX_PROBES = 12  # new or suggested models probed per run, to stay inside free limits
SUGGESTIONS = 3


@dataclass(frozen=True)
class Listed:
    """One model a provider lists. free/tools are known only where the provider says."""

    id: str
    free: bool | None = None
    tools: bool | None = None


@dataclass
class Listing:
    provider: str
    models: dict[str, Listed] = field(default_factory=dict)
    error: str | None = None  # why the list could not be read


@dataclass(frozen=True)
class Probe:
    answers: str  # "ok" or why not
    tools: str  # "ok", why not, or "" if not probed


@dataclass
class Gone:
    model: str
    aliases: list[str]
    suggestions: list[str]  # full LiteLLM model names, best first


@dataclass
class Report:
    date: str
    failing: list[tuple[str, str]]  # (model, reason) for models.yaml entries
    checked: int
    gone: list[Gone]
    new: dict[str, list[str]]  # provider -> new full model names
    baseline: dict[str, int]  # provider -> models saved on its first run
    unchecked: dict[str, str]  # provider -> why its list could not be read
    probes: dict[str, Probe]
    tiers: dict[str, str]  # full model name -> suggested tier

    @property
    def problems(self) -> bool:
        return bool(self.failing or self.gone)


# --- Reading provider lists -------------------------------------------------------------


def provider_id(model: str) -> tuple[str, str]:
    """'groq/openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b')."""
    provider, _, rest = model.partition("/")
    return provider, rest


def parse_listing(provider: str, payload: dict) -> dict[str, Listed]:
    if provider == "gemini":
        out = {}
        for m in payload.get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                mid = str(m.get("name", "")).removeprefix("models/")
                out[mid] = Listed(mid)
        return out
    out = {}
    for m in payload.get("data", []):
        mid = str(m.get("id", ""))
        if not mid:
            continue
        if provider == "openrouter":
            pricing = m.get("pricing") or {}
            try:
                free = all(float(pricing.get(k, 1)) == 0 for k in ("prompt", "completion"))
            except (TypeError, ValueError):
                free = None
            params = m.get("supported_parameters")
            tools = "tools" in params if isinstance(params, list) else None
            out[mid] = Listed(mid, free, tools)
        else:
            out[mid] = Listed(mid)
    return out


async def fetch_listing(provider: str, key: str, client: httpx.AsyncClient) -> Listing:
    url = PROVIDER_MODEL_LISTS[provider]
    listing = Listing(provider)
    try:
        if provider == "gemini":
            token = None
            while True:
                params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
                r = await client.get(url, params=params, headers={"x-goog-api-key": key})
                r.raise_for_status()
                payload = r.json()
                listing.models.update(parse_listing(provider, payload))
                token = payload.get("nextPageToken")
                if not token:
                    break
        else:
            r = await client.get(url, headers={"Authorization": f"Bearer {key}"})
            r.raise_for_status()
            listing.models = parse_listing(provider, r.json())
    except httpx.HTTPStatusError as exc:
        listing.error = f"HTTP {exc.response.status_code}"
    except (httpx.HTTPError, ValueError) as exc:
        listing.error = type(exc).__name__
    if listing.error is None and not listing.models:
        listing.error = "empty list"
    return listing


# --- Comparing ----------------------------------------------------------------------------


def guess_tier(catalog: Catalog, provider: str, listed: Listed) -> str:
    """OpenRouter says what's free. Otherwise copy the tier models.yaml uses for that provider
    when it is the same for all of them; when unsure, say paid (so it never gets probed)."""
    if provider == "openrouter":
        return "free" if listed.free else "paid"
    tiers = {e.tier for e in catalog.models() if e.provider == provider}
    return tiers.pop() if len(tiers) == 1 else "paid"


def _interesting(provider: str, listed: Listed) -> bool:
    # HailIQ uses only OpenRouter's free models; its paid list is long and churns daily.
    return provider != "openrouter" or bool(listed.free)


def compare(
    catalog: Catalog, listings: dict[str, Listing], previous: dict[str, list[str]]
) -> tuple[list[Gone], dict[str, list[str]], dict[str, int]]:
    in_yaml = {e.model for e in catalog.models()}
    gone: list[Gone] = []
    new: dict[str, list[str]] = {}
    baseline: dict[str, int] = {}
    for provider, listing in listings.items():
        if listing.error:
            continue
        for entry in (e for e in catalog.models() if e.provider == provider):
            _, mid = provider_id(entry.model)
            if mid in listing.models:
                continue
            aliases = [a for a, es in catalog.aliases.items() if entry in es]
            taken = {e.model for a in aliases for e in catalog.aliases[a]}
            pool = [
                f"{provider}/{m}"
                for m, listed in listing.models.items()
                if _interesting(provider, listed) and f"{provider}/{m}" not in taken
            ]
            best = sorted(
                pool,
                key=lambda m: (-difflib.SequenceMatcher(None, entry.model, m).ratio(), m),
            )
            gone.append(Gone(entry.model, aliases, best[:SUGGESTIONS]))
        if provider not in previous:
            baseline[provider] = len(listing.models)
            continue
        before = set(previous[provider])
        added = sorted(
            f"{provider}/{m}"
            for m, listed in listing.models.items()
            if m not in before
            and _interesting(provider, listed)
            and f"{provider}/{m}" not in in_yaml
        )
        if added:
            new[provider] = added
    return gone, new, baseline


def snapshot(listings: dict[str, Listing], previous: dict[str, list[str]]) -> dict:
    """Next week's 'previous': fresh lists, and last week's for providers that failed."""
    out = dict(previous)
    for provider, listing in listings.items():
        if not listing.error:
            out[provider] = sorted(listing.models)
    return out


# --- Probing ------------------------------------------------------------------------------


async def probe(entry: ModelEntry, settings: Settings, timeout_s: float, tools: bool) -> Probe:
    answers, _ = await check._check(entry, settings, timeout_s)
    tool_result = ""
    if tools:
        tool_result, _ = await check._check(entry, settings, timeout_s, tools=True)
    return Probe(answers, tool_result)


async def _gather_probes(
    entries: list[tuple[ModelEntry, bool]], settings: Settings, timeout_s: float
) -> list[Probe]:
    return list(await asyncio.gather(*(probe(e, settings, timeout_s, t) for e, t in entries)))


# --- The report ---------------------------------------------------------------------------


def yaml_entry(model: str, tier: str, probe_result: Probe | None) -> str:
    tools = ", tools: true" if probe_result and probe_result.tools == "ok" else ""
    line = f"- {{ model: {model}, tier: {tier}, data: may-train{tools} }}"
    if probe_result is None:
        return line + "   # not probed"
    if probe_result.answers != "ok":
        return line + f"   # probe failed: {probe_result.answers}"
    return line


def render(report: Report) -> str:
    out = [f"# HailIQ model report, {report.date}", ""]
    out.append("Nothing changes until a person edits `config/models.yaml` and reloads.")
    out.append("")
    out.append(f"## Models in models.yaml ({report.checked} free models probed)")
    if report.failing:
        out += [f"- **{m}**: {why}" for m, why in report.failing]
    else:
        out.append("All answered (and tool-tagged ones called the tool).")
    out.append("")
    out.append("## Gone at the provider")
    if not report.gone:
        out.append("None.")
    for g in report.gone:
        out.append(f"- **{g.model}** (in {', '.join(g.aliases)})")
        for s in g.suggestions:
            p = report.probes.get(s)
            state = "not probed" if p is None else f"answers {p.answers}, tools {p.tools or '-'}"
            out.append(f"  - possible replacement: {s} ({report.tiers.get(s, '?')}; {state})")
        if not g.suggestions:
            out.append("  - no replacement found at that provider")
    out.append("")
    out.append("## New at providers")
    if not report.new:
        out.append("None.")
    for models in report.new.values():
        for m in models:
            p = report.probes.get(m)
            state = "not probed" if p is None else f"answers {p.answers}, tools {p.tools or '-'}"
            out.append(f"- {m} ({report.tiers.get(m, '?')}; {state})")
    if report.baseline:
        out.append("")
        out += [
            f"First run for {p}: saved its list of {n} models; new ones show up next week."
            for p, n in report.baseline.items()
        ]
    if report.unchecked:
        out.append("")
        out.append("## Could not check")
        out += [f"- {p}: {why}" for p, why in report.unchecked.items()]

    suggestion_lines = []
    for g in report.gone:
        if not g.suggestions:
            continue
        passed = [s for s in g.suggestions if report.probes.get(s, Probe("", "")).answers == "ok"]
        pick = (passed or g.suggestions)[0]
        suggestion_lines.append(f"# {', '.join(g.aliases)}: replace {g.model} (gone)")
        tier = report.tiers.get(pick, "paid")
        suggestion_lines.append(yaml_entry(pick, tier, report.probes.get(pick)))
    working_new = [
        m
        for ms in report.new.values()
        for m in ms
        if report.probes.get(m, Probe("", "")).answers == "ok"
    ]
    if working_new:
        suggestion_lines.append("# new and working; add to an alias if wanted")
        suggestion_lines += [
            yaml_entry(m, report.tiers.get(m, "paid"), report.probes.get(m)) for m in working_new
        ]
    if suggestion_lines:
        out += ["", "## Suggested models.yaml change", ""]
        out.append("Check each provider's data terms before changing `data: may-train`.")
        out += ["", "```yaml", *suggestion_lines, "```"]
    return "\n".join(out) + "\n"


def summary(report: Report) -> str:
    parts = [
        f"{len(report.failing)} of {report.checked} models failing",
        f"{len(report.gone)} gone",
        f"{sum(len(v) for v in report.new.values())} new",
    ]
    if report.unchecked:
        parts.append(f"{len(report.unchecked)} providers not checked")
    lines = [", ".join(parts) + "."]
    lines += [f"Failing: {m}" for m, _ in report.failing[:5]]
    lines += [f"Gone: {g.model}" for g in report.gone[:5]]
    return "\n".join(lines)


async def build_report(
    catalog: Catalog,
    settings: Settings,
    previous: dict[str, list[str]],
    client: httpx.AsyncClient,
    date: str,
) -> tuple[Report, dict[str, Listing]]:
    timeout_s = min(catalog.request_timeout_seconds, 30)
    # 1. The models already in use (free only: probes must not cost money).
    current = [e for e in catalog.models() if e.tier == "free"]
    current_probes = await _gather_probes([(e, e.tools) for e in current], settings, timeout_s)
    failing = []
    for entry, p in zip(current, current_probes, strict=True):
        if p.answers != "ok":
            failing.append((entry.model, p.answers))
        elif entry.tools and p.tools != "ok":
            failing.append((entry.model, f"tool call: {p.tools}"))

    # 2. Provider lists.
    providers = sorted({e.provider for e in catalog.models()} & PROVIDER_MODEL_LISTS.keys())
    listings: dict[str, Listing] = {}
    for provider in providers:
        key = settings.key_for(provider)
        listings[provider] = (
            await fetch_listing(provider, key, client)
            if key
            else Listing(provider, error="no key in .env")
        )
    gone, new, baseline = compare(catalog, listings, previous)

    # 3. Probe suggestions and new models that look free.
    tiers: dict[str, str] = {}
    wanted: list[str] = []
    for model in [s for g in gone for s in g.suggestions] + [m for ms in new.values() for m in ms]:
        provider, mid = provider_id(model)
        tiers[model] = guess_tier(catalog, provider, listings[provider].models[mid])
        if tiers[model] == "free" and model not in wanted:
            wanted.append(model)
    wanted = wanted[:MAX_PROBES]
    fresh = [ModelEntry(m, "free", "may-train") for m in wanted]
    results = await _gather_probes([(e, True) for e in fresh], settings, timeout_s)
    probes = dict(zip(wanted, results, strict=True))
    report = Report(
        date=date,
        failing=failing,
        checked=len(current),
        gone=gone,
        new=new,
        baseline=baseline,
        unchecked={p: lst.error for p, lst in listings.items() if lst.error},
        probes=probes,
        tiers=tiers,
    )
    return report, listings


async def _main(settings: Settings) -> int:
    catalog = load_catalog(settings.models_file)
    state_file = settings.data_dir / "model-lists.json"
    previous = json.loads(state_file.read_text()) if state_file.exists() else {}
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    async with httpx.AsyncClient(timeout=30) as client:
        report, listings = await build_report(catalog, settings, previous, client, date)
    reports = settings.data_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"models-{date}.md"
    path.write_text(render(report))
    state_file.write_text(json.dumps(snapshot(listings, previous), indent=1, sort_keys=True))
    title = "HailIQ models need attention" if report.problems else "HailIQ weekly model report"
    notify(settings, title, f"{summary(report)}\nReport: {path}", urgent=report.problems)
    return 1 if report.problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)
    return asyncio.run(_main(get_settings()))


if __name__ == "__main__":
    sys.exit(main())
