"""`hailiq-watch-models`: the weekly model report. It finds problems and suggests changes;
a person makes them. Nothing here edits models.yaml.

Weekly on Voyager:
    docker compose exec -T hailiq hailiq-watch-models

1. Probes every free model in models.yaml (a plain reply, and a tool call for `tools: true`).
2. Asks each provider for the models its key can use, and compares:
   - gone: in models.yaml, not listed by the provider, and not answering
   - unlisted: not in the provider's list but answering (an alias like `*-latest` that the
     list leaves out), or paid and so not probed: worth a manual check, not an alert
   - new:  listed now but not last week (first run only saves the list)
3. Suggests replacements for gone models (same provider, closest name) and probes the
   suggestions and new models that look free. Paid models are never probed.
4. Writes data/reports/models-<date>.md and sends a short summary to ntfy.

Suggested entries always say `data: may-train`: check the provider's terms before changing it.
Only models the provider's list proves free (OpenRouter :free, all prices zero) are probed;
others are listed as leads to check by hand.
"""

import argparse
import asyncio
import difflib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from . import check
from .catalog import Catalog, ModelEntry, load_catalog
from .config import PROVIDER_MODEL_LISTS, Settings, get_settings
from .keystore import KeyStoreError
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
    needs_tools: bool = False  # the gone model was tools: true, so a replacement must be too
    # gone: unlisted and failing its probe | answers: unlisted but its probe passed (an alias
    # the list leaves out) | not_probed: unlisted and paid, so it can't be probed for free
    status: str = "gone"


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
    notes: list[str] = field(default_factory=list)

    @property
    def really_gone(self) -> list[Gone]:
        return [g for g in self.gone if g.status == "gone"]

    @property
    def unlisted(self) -> list[Gone]:
        return [g for g in self.gone if g.status != "gone"]

    @property
    def problems(self) -> bool:
        return bool(self.failing or self.really_gone)


# --- Reading provider lists -------------------------------------------------------------


def provider_id(model: str) -> tuple[str, str]:
    """'groq/openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b')."""
    provider, _, rest = model.partition("/")
    return provider, rest


# Model IDs as providers write them. Anything else is skipped: names end up in Markdown and
# in copyable YAML, so they must not carry markup, quotes or newlines.
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
MAX_MODELS = 5000
MAX_PAGES = 20


def _openrouter_free(model: dict) -> bool | None:
    """Free only if it is a :free model and every listed price is zero. None if unclear."""
    pricing = model.get("pricing")
    if not isinstance(pricing, dict) or not pricing:
        return None
    try:
        zero = all(float(v) == 0 for v in pricing.values())
    except (TypeError, ValueError):
        return None
    return zero and str(model.get("id", "")).endswith(":free")


def parse_listing(provider: str, payload) -> dict[str, Listed]:
    if not isinstance(payload, dict):
        return {}
    items = payload.get("models" if provider == "gemini" else "data")
    out: dict[str, Listed] = {}
    for m in items if isinstance(items, list) else []:
        if not isinstance(m, dict) or len(out) >= MAX_MODELS:
            continue
        if provider == "gemini":
            methods = m.get("supportedGenerationMethods")
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
            mid = str(m.get("name", "")).removeprefix("models/")
        else:
            mid = str(m.get("id", ""))
        if not _MODEL_ID.match(mid):
            continue
        if provider == "openrouter":
            params = m.get("supported_parameters")
            tools = "tools" in params if isinstance(params, list) else None
            out[mid] = Listed(mid, _openrouter_free(m), tools)
        else:
            out[mid] = Listed(mid)
    return out


async def fetch_listing(provider: str, key: str, client: httpx.AsyncClient) -> Listing:
    url = PROVIDER_MODEL_LISTS[provider]
    listing = Listing(provider)
    try:
        if provider == "gemini":
            token, seen = None, set()
            for _ in range(MAX_PAGES):
                params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
                r = await client.get(url, params=params, headers={"x-goog-api-key": key})
                r.raise_for_status()
                payload = r.json()
                listing.models.update(parse_listing(provider, payload))
                token = payload.get("nextPageToken") if isinstance(payload, dict) else None
                if not token or token in seen:
                    break
                seen.add(token)
        else:
            r = await client.get(url, headers={"Authorization": f"Bearer {key}"})
            r.raise_for_status()
            listing.models = parse_listing(provider, r.json())
    except httpx.HTTPStatusError as exc:
        listing.error = f"HTTP {exc.response.status_code}"
    except Exception as exc:  # noqa: BLE001 - one provider's bad answer must not end the run
        listing.error = type(exc).__name__
    if listing.error is None and not listing.models:
        listing.error = "empty list"
    return listing


# --- Comparing ----------------------------------------------------------------------------


def guess_tier(catalog: Catalog, provider: str, listed: Listed) -> str:
    """'free' only where the provider's own list proves it (an OpenRouter :free model with
    every price zero). Elsewhere a key's billing can't be seen from here, so 'unknown':
    those models are never probed automatically. Probe them by hand once added."""
    if provider == "openrouter":
        return "free" if listed.free else "paid"
    return "unknown"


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
            aliases = [a for a, es in catalog.all_aliases().items() if entry in es]
            taken = {e.model for a in aliases for e in catalog.all_aliases()[a]}
            pool = [
                f"{provider}/{m}"
                for m, listed in listing.models.items()
                if _interesting(provider, listed) and f"{provider}/{m}" not in taken
            ]
            best = sorted(
                pool,
                key=lambda m: (-difflib.SequenceMatcher(None, entry.model, m).ratio(), m),
            )
            gone.append(Gone(entry.model, aliases, best[:SUGGESTIONS], entry.tools))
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


def yaml_entry(model: str, tier: str, probe_result: Probe) -> str:
    """One models.yaml line. Only models that passed their probes get here."""
    entry = {"model": model, "tier": tier, "data": "may-train"}
    if probe_result.tools == "ok":
        entry["tools"] = True
    return "- " + yaml.safe_dump(entry, default_flow_style=True, sort_keys=False).strip()


def _text(value: str) -> str:
    """Provider text for Markdown: one line, no backticks, shown as code."""
    return "`" + " ".join(str(value).replace("`", "'").split())[:200] + "`"


def _passes(p: Probe | None, needs_tools: bool) -> bool:
    return p is not None and p.answers == "ok" and (not needs_tools or p.tools == "ok")


def _state(p: Probe | None) -> str:
    if p is None:
        return "not probed"
    return f"answers {_text(p.answers)}, tools {_text(p.tools or '-')}"


def render(report: Report) -> str:
    out = [f"# HailIQ model report, {report.date}", ""]
    out.append("Nothing changes until a person edits `config/models.yaml` and reloads.")
    out.append("")
    out.append(f"## Models in models.yaml ({report.checked} free models probed)")
    if report.failing:
        out += [f"- **{m}**: {_text(why)}" for m, why in report.failing]
    else:
        out.append("All answered (and tool-tagged ones called the tool).")
    out.append("")
    out.append("## Gone at the provider")
    if not report.really_gone:
        out.append("None.")
    for g in report.really_gone:
        need = ", needs tools" if g.needs_tools else ""
        out.append(f"- **{g.model}** (in {', '.join(g.aliases)}{need})")
        _leads(out, report, g)
    if report.unlisted:
        out.append("")
        out.append("## Not in the provider's list")
        out.append("Providers leave some IDs (aliases like `*-latest`) out of their lists.")
        for g in report.unlisted:
            where = f"in {', '.join(g.aliases)}"
            if g.status == "answers":
                out.append(f"- {g.model} ({where}): still answers. Nothing to do.")
            else:
                alias = g.aliases[0] if g.aliases else "<alias>"
                out.append(
                    f"- **{g.model}** ({where}): paid, so not probed. Check it with "
                    f"`hailiq-check-models --include-paid --alias {alias}`."
                )
                _leads(out, report, g)
    out.append("")
    out.append("## New at providers")
    if not report.new:
        out.append("None.")
    for models in report.new.values():
        for m in models:
            out.append(f"- {m} ({report.tiers.get(m, '?')}; {_state(report.probes.get(m))})")
    if report.baseline:
        out.append("")
        out += [
            f"First run for {p}: saved its list of {n} models; new ones show up next week."
            for p, n in report.baseline.items()
        ]
    if report.unchecked:
        out.append("")
        out.append("## Could not check")
        out += [f"- {p}: {_text(why)}" for p, why in report.unchecked.items()]
    if report.notes:
        out.append("")
        out += [f"Note: {n}" for n in report.notes]

    # Only models that passed what the old one needed (an answer, and a tool call if it was
    # tools: true) become copyable YAML. The rest stay leads above, to try by hand.
    suggestion_lines = []
    for g in report.really_gone:
        pick = next(
            (s for s in g.suggestions if _passes(report.probes.get(s), g.needs_tools)), None
        )
        if pick is None:
            continue
        suggestion_lines.append(f"# {', '.join(g.aliases)}: replace {g.model} (gone)")
        suggestion_lines.append(yaml_entry(pick, report.tiers[pick], report.probes[pick]))
    working_new = [
        m for ms in report.new.values() for m in ms if _passes(report.probes.get(m), False)
    ]
    if working_new:
        suggestion_lines.append("# new and working; add to an alias if wanted")
        suggestion_lines += [yaml_entry(m, report.tiers[m], report.probes[m]) for m in working_new]
    if suggestion_lines:
        out += ["", "## Suggested models.yaml change", ""]
        out.append("Check each provider's data terms before changing `data: may-train`.")
        out += ["", "```yaml", *suggestion_lines, "```"]
    return "\n".join(out) + "\n"


def _leads(out: list[str], report: Report, g: Gone) -> None:
    for s in g.suggestions:
        out.append(f"  - lead: {s} ({report.tiers.get(s, '?')}; {_state(report.probes.get(s))})")
    if not g.suggestions:
        out.append("  - no replacement found at that provider")


def summary(report: Report) -> str:
    parts = [
        f"{len(report.failing)} of {report.checked} models failing",
        f"{len(report.really_gone)} gone",
        f"{sum(len(v) for v in report.new.values())} new",
    ]
    paid_unlisted = [g for g in report.unlisted if g.status == "not_probed"]
    if paid_unlisted:
        parts.append(f"{len(paid_unlisted)} paid not listed (check by hand)")
    if report.unchecked:
        parts.append(f"{len(report.unchecked)} providers not checked")
    lines = [", ".join(parts) + "."]
    lines += [f"Failing: {m}" for m, _ in report.failing[:5]]
    lines += [f"Gone: {g.model}" for g in report.really_gone[:5]]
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
            else Listing(provider, error="no key set")
        )
    gone, new, baseline = compare(catalog, listings, previous)
    # A model missing from the list may still answer: providers leave aliases out.
    answered = {e.model for e, p in zip(current, current_probes, strict=True) if p.answers == "ok"}
    tier_of = {e.model: e.tier for e in catalog.models()}
    for g in gone:
        if g.model in answered:
            g.status = "answers"
        elif tier_of.get(g.model) != "free":
            g.status = "not_probed"

    # 3. Probe suggestions and new models the provider's own list shows as free.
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


def load_previous(state_file: Path) -> tuple[dict[str, list[str]], str | None]:
    """Last week's lists. A damaged file starts over (and says so) instead of ending the run."""
    if not state_file.exists():
        return {}, None
    try:
        data = json.loads(state_file.read_text())
        if isinstance(data, dict) and all(
            isinstance(k, str) and isinstance(v, list) and all(isinstance(i, str) for i in v)
            for k, v in data.items()
        ):
            return data, None
    except (ValueError, OSError):
        pass
    return {}, f"{state_file.name} was damaged; this run starts the lists over."


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


async def _main(settings: Settings) -> int:
    catalog = load_catalog(settings.models_file)
    state_file = settings.data_dir / "model-lists.json"
    previous, note = load_previous(state_file)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    async with httpx.AsyncClient(timeout=30) as client:
        report, listings = await build_report(catalog, settings, previous, client, date)
    if note:
        report.notes.append(note)
    reports = settings.data_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"models-{date}.md"
    _write_atomic(path, render(report))
    _write_atomic(state_file, json.dumps(snapshot(listings, previous), indent=1, sort_keys=True))
    title = "HailIQ models need attention" if report.problems else "HailIQ weekly model report"
    notify(settings, title, f"{summary(report)}\nReport: {path}", urgent=report.problems)
    return 1 if report.problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)
    settings = get_settings()
    try:
        settings.attach_keystore()
    except KeyStoreError as exc:
        print(exc, file=sys.stderr)
        return 2
    return asyncio.run(_main(settings))


if __name__ == "__main__":
    sys.exit(main())
