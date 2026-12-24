"""Discover model changes and report the weekly health of configured routes.

Verified free routes are probed for an answer and for tool calls where tagged. Provider
listings are compared with the catalog and last week's snapshot. A missing listing confirms
retirement only when the probe reports model-not-found. Other absences remain unconfirmed,
paid and unchecked, or known to answer.

The report offers catalog-ready replacements from passing, verified routes with the required
capabilities. Newly listed routes remain discovery leads until their credential and endpoint
are verified. A rate limit, a provider-side error or a timeout is temporary: it is reported
but needs no attention until it has happened on several check days in a row. The command
writes a dated Markdown report, the same results as JSON for the admin dashboard, and a listing
snapshot, and sends a short status summary to the configured ntfy topic.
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

SUGGESTIONS = 3
# Probe outcomes that say the provider is busy or unwell, not that the model is down.
TEMPORARY = frozenset({"rate_limited", "timeout", "provider_error"})
# A temporary failure on this many check days in a row needs attention after all.
REPEAT_DAYS = 3


@dataclass(frozen=True)
class Listed:
    """One model a provider lists. free/tools are known only where the provider says.

    Attributes:
        id: Provider-native model identifier.
        free: Whether public listing metadata established zero pricing.
        tools: Whether the listing reports tool support.
    """

    id: str
    free: bool | None = None
    tools: bool | None = None


@dataclass
class Listing:
    """Record a provider's model enumeration or the safe reason it could not be read.

    Attributes:
        provider: Provider whose model list was checked.
        models: Normalized entries indexed by provider-native ID.
        error: Safe explanation when discovery did not produce a usable listing.
    """

    provider: str
    models: dict[str, Listed] = field(default_factory=dict)
    error: str | None = None  # why the list could not be read


@dataclass(frozen=True)
class Probe:
    """Record a model's answers, tool-call results and typed health outcome.

    Attributes:
        answers: Outcome text for a basic health probe.
        tools: Outcome text for a tool call when requested.
        outcome: Typed basic probe result used for retirement classification.
        entry: Catalog entry used for the probe, when available.
        tool_outcome: Typed tool probe result, "ok" when the tool was not probed.
    """

    answers: str  # "ok" or why not
    tools: str  # "ok", why not, or "" if not probed
    outcome: str = "ok"
    entry: ModelEntry | None = None
    tool_outcome: str = "ok"


@dataclass
class Gone:
    """Track an unlisted model, its aliases and replacement leads pending probe classification.

    Attributes:
        model: Configured model missing from the provider's discovery response.
        aliases: Aliases that use the unlisted model.
        suggestions: Ranked alternatives listed by the provider.
        needs_tools: Whether a replacement must support tool calls.
        status: Retirement, answering, unchecked paid or unconfirmed status.
    """

    model: str
    aliases: list[str]
    suggestions: list[str]  # full LiteLLM model names, best first
    needs_tools: bool = False  # the gone model was tools: true, so a replacement must be too
    # gone: model-not-found | answers: probe passed | not_probed: paid | unconfirmed: other
    status: str = "unconfirmed"


@dataclass
class Report:
    """Collect model probe outcomes, discovered and unlisted models, and checked provider lists.

    Attributes:
        date: Date label used in the report filename and heading.
        failing: Configured models that need attention, with safe probe failure descriptions.
        checked: Number of configured free models assessed.
        gone: Configured entries missing from a successful provider listing.
        new: Newly discovered model IDs grouped by provider.
        baseline: Saved entry counts for providers observed for the first time.
        unchecked: Providers whose model lists were unavailable.
        probes: Available health and tool results for model IDs.
        tiers: Billing classifications suggested for discovery leads.
        notes: Operational notes, such as a recovered listing snapshot error.
        temporary: Configured models that failed for a reason that should pass by itself.
        temporary_days: Check days in a row that each model has failed that way.
    """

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
    temporary: list[tuple[str, str]] = field(default_factory=list)  # not in failing
    temporary_days: dict[str, int] = field(default_factory=dict)

    @property
    def really_gone(self) -> list[Gone]:
        """Select unlisted models whose probes confirmed model-not-found.

        Returns:
            Confirmed retirement entries.
        """
        return [g for g in self.gone if g.status == "gone"]

    @property
    def unlisted(self) -> list[Gone]:
        """Select missing entries without confirmed retirement.

        Returns:
            Unlisted models that answer, were skipped or failed inconclusively.
        """
        return [g for g in self.gone if g.status != "gone"]

    @property
    def problems(self) -> bool:
        """Check whether the report contains findings that warrant notice.

        Returns:
            Whether a configured model is down or a retirement was confirmed.
        """
        return bool(self.failing or self.really_gone)


# --- Reading provider lists -------------------------------------------------------------


def provider_id(model: str) -> tuple[str, str]:
    """Separate a LiteLLM model ID into provider and native model names.

    Args:
        model: Provider-qualified model ID.

    Returns:
        The provider prefix and provider-native model identifier.
    """
    provider, _, rest = model.partition("/")
    return provider, rest


# Model IDs as providers write them. Anything else is skipped: names end up in Markdown and
# in copyable YAML, so they must not carry markup, quotes or newlines.
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
MAX_MODELS = 5000
MAX_PAGES = 20


def _openrouter_free(model: dict) -> bool | None:
    """Check a listed OpenRouter model for zero pricing and the free variant suffix.

    Args:
        model: Raw entry from the OpenRouter model catalog.

    Returns:
        True for a proven free listing, False for a priced variant, or None when pricing is unclear.
    """
    pricing = model.get("pricing")
    if not isinstance(pricing, dict) or not pricing:
        return None
    try:
        zero = all(float(v) == 0 for v in pricing.values())
    except (TypeError, ValueError):
        return None
    return zero and str(model.get("id", "")).endswith(":free")


def parse_listing(provider: str, payload) -> dict[str, Listed]:
    """Normalize an OpenAI-style or Gemini model list and filter malformed entries.

    Args:
        provider: Provider whose listing format is being decoded
        payload: Decoded model listing from the provider.

    Returns:
        Provider-native model IDs paired with their listing metadata.
    """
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
    """Fetch a provider's model list over HTTP, following Gemini pagination.

    Args:
        provider: Provider identifier.
        key: Provider credential for the listing request
        client: HTTP client for provider discovery.

    Returns:
        Normalized models or a safe failure in the listing result.
    """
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
    """Infer a candidate's tier only from the supported listing metadata.

    Args:
        catalog: Catalog passed by the report builder
        provider: Provider whose billing metadata is available
        listed: Discovered model with optional free pricing information.

    Returns:
        The proposed tier, or unknown when account billing cannot be inferred.
    """
    if provider == "openrouter":
        return "free" if listed.free else "paid"
    return "unknown"


def _interesting(provider: str, listed: Listed) -> bool:
    """Decide whether a discovery entry is relevant to the weekly report.

    Args:
        provider: Provider whose discovery list is being filtered
        listed: Discovered model and known pricing metadata.

    Returns:
        Whether the entry should appear among discovery and replacement leads.
    """
    # HailIQ uses only OpenRouter's free models; its paid list is long and churns daily.
    return provider != "openrouter" or bool(listed.free)


def compare(
    catalog: Catalog, listings: dict[str, Listing], previous: dict[str, list[str]]
) -> tuple[list[Gone], dict[str, list[str]], dict[str, int]]:
    """Compare the catalog and current provider listings with the previous snapshot.

    Args:
        catalog: Configured aliases and model entries
        listings: Current results by provider
        previous: Prior snapshot of provider-native model IDs.

    Returns:
        Unlisted configured models, newly seen models and model counts for first-time listings.
    """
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
    """Build the next snapshot using the latest successful listing per provider.

    Args:
        listings: Current provider discovery results
        previous: Last successfully saved IDs by provider.

    Returns:
        Model IDs keyed by provider.
    """
    out = dict(previous)
    for provider, listing in listings.items():
        if not listing.error:
            out[provider] = sorted(listing.models)
    return out


# --- Probing ------------------------------------------------------------------------------


async def probe(
    entry: ModelEntry, settings: Settings, timeout_s: float, tools: bool, catalog: Catalog
) -> Probe:
    """Combine the health probe and, for responsive models, the optional tool probe.

    Args:
        entry: Model to probe.
        settings: Active credentials.
        timeout_s: Timeout per probe.
        tools: Whether to exercise tool calling.
        catalog: Catalog containing the model's credential binding.

    Returns:
        Display results and the typed outcome of the health probe.
    """
    answers = await check._check(entry, settings, timeout_s, catalog=catalog)
    tool_result, tool_outcome = "", "ok"
    if tools and answers.outcome == "ok":
        called = await check._check(entry, settings, timeout_s, tools=True, catalog=catalog)
        tool_result, tool_outcome = called.text, called.outcome
    return Probe(answers.text, tool_result, answers.outcome, entry, tool_outcome)


async def _gather_probes(
    entries: list[tuple[ModelEntry, bool]], settings: Settings, timeout_s: float, catalog: Catalog
) -> list[Probe]:
    """Run model probes concurrently and return results in input order.

    Args:
        entries: Models paired with their tool-test flag.
        settings: Active credentials.
        timeout_s: Timeout per probe.
        catalog: Catalog used to check billing eligibility.

    Returns:
        The completed probes in the same order as entries.
    """
    return list(
        await asyncio.gather(*(probe(e, settings, timeout_s, t, catalog) for e, t in entries))
    )


# --- The report ---------------------------------------------------------------------------


def yaml_entry(model: str, tier: str, probe_result: Probe) -> str:
    """Render one verified replacement using the model's known routing settings.

    Args:
        model: Provider-qualified model ID
        tier: Documented billing tier
        probe_result: Passing provider probe and any existing catalog metadata.

    Returns:
        A YAML list item for models.yaml.
    """
    configured = probe_result.entry
    entry = {"model": model, "tier": tier, "data": configured.data if configured else "may-train"}
    if configured and configured.credential:
        entry["credential"] = configured.credential
    if (configured and configured.tools) or (not configured and probe_result.tools == "ok"):
        entry["tools"] = True
    if configured and configured.transcription_capabilities:
        entry["capabilities"] = sorted(configured.transcription_capabilities)
    return "- " + yaml.safe_dump(entry, default_flow_style=True, sort_keys=False).strip()


def _text(value: str) -> str:
    """Format provider diagnostics safely for a Markdown code span.

    Args:
        value: Text or other display value to normalize.

    Returns:
        A bounded single-line diagnostic.
    """
    return "`" + " ".join(str(value).replace("`", "'").split())[:200] + "`"


def _passes(p: Probe | None, needs_tools: bool) -> bool:
    """Check that a replacement answered and, if required, completed a tool call.

    Args:
        p: Probe result, or None when unchecked
        needs_tools: Whether tool-call support is required.

    Returns:
        Whether the result satisfies the replacement's probe requirements.
    """
    return p is not None and p.answers == "ok" and (not needs_tools or p.tools == "ok")


def _state(p: Probe | None) -> str:
    """Describe how a listed or configured model was checked.

    Args:
        p: Probe result or None when the model was not probed.

    Returns:
        Short status displayed next to a model.
    """
    if p is None:
        return "not probed"
    return f"answers {_text(p.answers)}, tools {_text(p.tools or '-')}"


def render(report: Report) -> str:
    """Format the weekly model report and any verified replacement candidates as Markdown.

    Args:
        report: Collected discovery and probe results.

    Returns:
        The complete report text.
    """
    out = [f"# HailIQ model report, {report.date}", ""]
    out.append("Nothing changes until a person edits `config/models.yaml` and reloads.")
    out.append("")
    out.append(f"## Models in models.yaml ({report.checked} free models checked)")
    if report.failing:
        out += [f"- **{m}**: {_text(why)}" for m, why in report.failing]
    elif report.temporary:
        out.append("None down.")
    else:
        out.append("All answered (and tool-tagged ones called the tool).")
    if report.temporary:
        out += ["", "## Temporarily unavailable"]
        out.append("Busy, erroring or slow at the provider when checked. Nothing to do.")
        out += [f"- {m}: {_text(why)}" for m, why in report.temporary]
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
            elif g.status == "not_probed":
                alias = g.aliases[0] if g.aliases else "<alias>"
                out.append(
                    f"- **{g.model}** ({where}): paid, so not probed. Check it with "
                    f"`hailiq-check-models --include-paid --alias {alias}`."
                )
            else:
                out.append(
                    f"- **{g.model}** ({where}): unconfirmed. Recheck provider availability."
                )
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
            (
                s
                for s in g.suggestions
                if _replacement_passes(
                    report.probes.get(g.model), report.probes.get(s), g.needs_tools
                )
            ),
            None,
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


def _replacement_passes(old: Probe | None, candidate: Probe | None, needs_tools: bool) -> bool:
    """Check that a proven replacement preserves the old endpoint's routing requirements.

    Args:
        old: Probe and metadata for the retired model.
        candidate: Probe and metadata for its proposed replacement.
        needs_tools: Whether the retired model was tagged for tool requests.

    Returns:
        Whether the candidate can be suggested for the affected aliases.
    """
    if not _passes(candidate, needs_tools):
        return False
    if old is None or old.entry is None or candidate.entry is None:
        return True
    return (
        candidate.entry.kind == old.entry.kind
        and (old.entry.data != "no-train" or candidate.entry.data == "no-train")
        and old.entry.transcription_capabilities <= candidate.entry.transcription_capabilities
    )


def _leads(out: list[str], report: Report, g: Gone) -> None:
    """Append the candidate names and probe states for a retired model to the report.

    Args:
        out: Markdown lines to update
        report: Report containing candidate probe results and tiers
        g: Retired model and its ranked candidates.
    """
    for s in g.suggestions:
        out.append(f"  - lead: {s} ({report.tiers.get(s, '?')}; {_state(report.probes.get(s))})")
    if not g.suggestions:
        out.append("  - no replacement found at that provider")


def results(report: Report, finished: datetime) -> dict:
    """Build the JSON results that the admin dashboard lays out (see `reports.py`).

    Args:
        report: Collected discovery and probe results.
        finished: When the run ended, in UTC.

    Returns:
        JSON-serializable outcomes with the same bounded diagnostics as the Markdown report.
    """
    return {
        "finished": finished.strftime("%Y-%m-%d %H:%M"),
        "checked": report.checked,
        "failing": [{"model": m, "reason": _text(why).strip("`")} for m, why in report.failing],
        "temporary": [{"model": m, "reason": _text(why).strip("`")} for m, why in report.temporary],
        "temporary_days": report.temporary_days,
        "gone": [{"model": g.model, "aliases": g.aliases} for g in report.really_gone],
        "new": [m for models in report.new.values() for m in models],
        "by_hand": [g.model for g in report.unlisted if g.status == "not_probed"],
        "unchecked": {p: _text(why).strip("`") for p, why in report.unchecked.items()},
    }


def summary(report: Report) -> str:
    """Summarize failures, confirmed retirements and discoveries for alerts.

    Args:
        report: Collected discovery and probe results.

    Returns:
        A multi-line plain text summary.
    """
    parts = [
        f"{len(report.failing)} of {report.checked} models failing",
        f"{len(report.really_gone)} gone",
        f"{sum(len(v) for v in report.new.values())} new",
    ]
    if report.temporary:
        parts.append(f"{len(report.temporary)} temporarily unavailable")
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
    """Probe eligible configured models, read provider lists and classify missing models.

    Args:
        catalog: Configured models and verified credential bindings
        settings: Active credentials and gateway settings
        previous: Last saved discovery snapshot
        client: HTTP client for discovery
        date: Date label used in the report.

    Returns:
        The report and fresh provider listings for the next persistence step.
    """
    timeout_s = min(catalog.request_timeout_seconds, 30)
    # 1. The models already in use (free only: probes must not cost money).
    current = [e for e in catalog.models() if e.tier == "free"]
    current_probes = await _gather_probes(
        [(e, e.tools) for e in current], settings, timeout_s, catalog
    )
    failing, temporary = [], []
    for entry, p in zip(current, current_probes, strict=True):
        if p.answers != "ok":
            outcome, why = p.outcome, p.answers
        elif entry.tools and p.tools != "ok":
            outcome, why = p.tool_outcome, f"tool call: {p.tools}"
        else:
            continue
        (temporary if outcome in TEMPORARY else failing).append((entry.model, why))

    # 2. Provider lists.
    providers = sorted({e.provider for e in catalog.models()} & PROVIDER_MODEL_LISTS.keys())
    listings: dict[str, Listing] = {}
    for provider in providers:
        refs = [
            settings.key_for(p.secret_ref)
            for p in catalog.credentials.values()
            if p.provider == provider
        ]
        key = settings.key_for(provider) or next((value for value in refs if value), None)
        listings[provider] = (
            await fetch_listing(provider, key, client)
            if key
            else Listing(provider, error="no key set")
        )
    gone, new, baseline = compare(catalog, listings, previous)
    # A model missing from the list may still answer: providers leave aliases out.
    outcomes = {e.model: p.outcome for e, p in zip(current, current_probes, strict=True)}
    for g in gone:
        g.status = {
            "ok": "answers",
            "not_found": "gone",
            None: "not_probed",
        }.get(outcomes.get(g.model), "unconfirmed")

    # Discovery can report a price but cannot verify a private credential for a new endpoint.
    probes = {e.model: result for e, result in zip(current, current_probes, strict=True)}
    tiers: dict[str, str] = {}
    for model in [s for g in gone for s in g.suggestions] + [m for ms in new.values() for m in ms]:
        provider, mid = provider_id(model)
        tiers[model] = (
            "free"
            if model in probes
            else guess_tier(catalog, provider, listings[provider].models[mid])
        )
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
        temporary=temporary,
    )
    return report, listings


def load_previous(state_file: Path) -> tuple[dict[str, list[str]], str | None]:
    """Read and validate the previous provider listing from disk.

    Args:
        state_file: Path to the saved JSON discovery data.

    Returns:
        The last snapshot and an optional note if it could not be recovered.
    """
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


def flag_repeats(report: Report, reports: Path) -> None:
    """Move models that keep failing temporarily to the failures that need attention.

    Counts days rather than runs, so pressing "Run model check now" a few times during one
    busy spell doesn't raise the alert.

    Args:
        report: Today's report, updated in place.
        reports: Folder with the earlier runs' results, read before today's are written.
    """
    last_date, last = "", {}
    paths = sorted(reports.glob("models-????-??-??.json"))
    if paths:
        try:
            last = json.loads(paths[-1].read_text())["temporary_days"]
            last_date = paths[-1].stem.removeprefix("models-")
        except (OSError, ValueError, KeyError, TypeError):
            pass  # damaged, or from before days were counted
    still_temporary = []
    for model, why in report.temporary:
        before = last.get(model, 0) if isinstance(last, dict) else 0
        before = before if isinstance(before, int) else 0
        days = max(before, 1) if last_date == report.date else before + 1
        report.temporary_days[model] = days
        if days >= REPEAT_DAYS:
            report.failing.append((model, f"{days} check days in a row: {why}"))
        else:
            still_temporary.append((model, why))
    report.temporary = still_temporary


def _write_atomic(path: Path, text: str) -> None:
    """Stage text beside the destination file and replace it atomically.

    Args:
        path: Destination report or snapshot path
        text: Complete text to publish.

    Raises:
        OSError: The report directory is unwritable or replacement fails.
    """
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


async def _main(settings: Settings) -> int:
    """Run provider discovery and write the dated report and updated listing snapshot.

    Args:
        settings: Gateway settings with credentials and report directory.

    Returns:
        The command exit code based on findings and notification delivery.

    Raises:
        CatalogError: The model catalog is invalid.
        OSError: Reports or the listing snapshot cannot be written.
    """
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
    flag_repeats(report, reports)
    path = reports / f"models-{date}.md"
    # Results first: the dashboard looks for the Markdown file, then the JSON beside it.
    _write_atomic(path.with_suffix(".json"), json.dumps(results(report, datetime.now(UTC))))
    _write_atomic(path, render(report))
    _write_atomic(state_file, json.dumps(snapshot(listings, previous), indent=1, sort_keys=True))
    title = "HailIQ models need attention" if report.problems else "HailIQ weekly model report"
    notify(settings, title, f"{summary(report)}\nReport: {path}", urgent=report.problems)
    return 1 if report.problems else 0


def main(argv: list[str] | None = None) -> int:
    """Load CLI settings and run the weekly discovery and notification job.

    Args:
        argv: Command-line arguments, or None to use the current process arguments.

    Returns:
        The command exit code.

    Raises:
        SystemExit: CLI arguments are invalid or request help.
    """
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
