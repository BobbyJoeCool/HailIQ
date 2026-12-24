"""Provider discovery, typed probe outcomes and weekly report rendering."""

import asyncio
import json

import httpx
import pytest

from hailiq import watch
from hailiq.catalog import Catalog, ModelEntry
from hailiq.config import Settings
from hailiq.reports import latest
from hailiq.watch import Listed, Listing, Probe, compare, parse_listing, render

GROQ = ModelEntry("groq/openai/gpt-oss-120b", "free", "no-train", tools=True)
CEREBRAS_OLD = ModelEntry("cerebras/llama-3.3-70b", "free", "may-train")
CEREBRAS = ModelEntry("cerebras/gpt-oss-120b", "free", "may-train", tools=True)
OR_FREE = ModelEntry("openrouter/google/gemma-4-31b-it:free", "free", "may-train")
OPENAI = ModelEntry("openai/gpt-mini-latest", "paid", "no-train", tools=True)

CATALOG = Catalog(
    aliases={
        "fast": (CEREBRAS_OLD, GROQ, OR_FREE, OPENAI),
        "smart": (GROQ, CEREBRAS),
    }
)


def listing(provider, *ids, **listed):
    """Create a synthetic provider model listing for comparison tests.

    Args:
        provider: Provider name associated with the list
        *ids: Model IDs with default discovery metadata
        **listed: Model entries with explicit price or tool metadata.

    Returns:
        The provider listing with default and overridden model entries.
    """
    lst = Listing(provider)
    lst.models = {i: Listed(i) for i in ids}
    lst.models.update(listed)
    return lst


def test_parse_openai_style_list():
    """Parse model IDs from an OpenAI-style discovery response."""
    payload = {"data": [{"id": "qwen-3.8-27b"}, {"id": "gpt-oss-120b"}, {"object": "model"}]}
    assert set(parse_listing("cerebras", payload)) == {"qwen-3.8-27b", "gpt-oss-120b"}


def test_parse_openrouter_reads_price_and_tools():
    """Extract pricing and tool support from the OpenRouter listing."""
    payload = {
        "data": [
            {
                "id": "a/free:free",
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["tools", "temperature"],
            },
            {"id": "a/paid", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
            {"id": "a/odd", "pricing": {"prompt": "-", "completion": "0"}},
        ]
    }
    got = parse_listing("openrouter", payload)
    assert got["a/free:free"] == Listed("a/free:free", True, True)
    assert got["a/paid"].free is False and got["a/paid"].tools is None
    assert got["a/odd"].free is None


def test_parse_gemini_keeps_chat_models_only():
    """Keep only Gemini entries that support chat-style content generation."""
    payload = {
        "models": [
            {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/text-embedding-9", "supportedGenerationMethods": ["embedContent"]},
        ]
    }
    assert list(parse_listing("gemini", payload)) == ["gemini-3.5-flash"]


def test_fetch_sends_the_key_and_pages_gemini():
    """Authenticate Gemini discovery in a header and follow pagination tokens."""
    seen = []

    def handler(request):
        """Record each Gemini discovery call and return the selected listing page.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A mocked page of Gemini models.
        """
        seen.append(request)
        if "pageToken" not in request.url.params:
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/g1", "supportedGenerationMethods": ["generateContent"]}
                    ],
                    "nextPageToken": "p2",
                },
            )
        return httpx.Response(
            200,
            json={
                "models": [{"name": "models/g2", "supportedGenerationMethods": ["generateContent"]}]
            },
        )

    async def go():
        """Fetch all Gemini listing pages through the mock transport.

        Returns:
            The combined model listing.
        """
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await watch.fetch_listing("gemini", "gem-key", c)

    result = asyncio.run(go())
    assert set(result.models) == {"g1", "g2"}
    assert all(r.headers["x-goog-api-key"] == "gem-key" for r in seen)
    assert all("key" not in r.url.params for r in seen)  # never in the URL, where logs see it


@pytest.mark.parametrize(
    "response, error",
    [
        (httpx.Response(401, json={}), "HTTP 401"),
        (httpx.Response(200, json={"data": []}), "empty list"),
    ],
)
def test_fetch_failure_is_reported_not_raised(response, error):
    """Return a safe listing error for rejected or unusable discovery responses.

    Args:
        response: HTTP response from the upstream operation.
        error: Expected error text or classification.
    """

    async def go():
        """Fetch a model list from a provider returning the parameterized response.

        Returns:
            The discovery result containing a safe failure.
        """
        transport = httpx.MockTransport(lambda r: response)
        async with httpx.AsyncClient(transport=transport) as c:
            return await watch.fetch_listing("groq", "k", c)

    assert asyncio.run(go()).error == error


def test_gone_model_gets_same_provider_suggestions():
    """Rank same-provider model leads for an unlisted configured model."""
    listings = {"cerebras": listing("cerebras", "gpt-oss-120b", "llama-4-70b", "qwen-3.8-27b")}
    gone, _, _ = compare(CATALOG, listings, previous={})
    assert len(gone) == 1
    g = gone[0]
    assert g.model == "cerebras/llama-3.3-70b" and g.aliases == ["fast"]
    # Closest name first; gpt-oss-120b is not in `fast`, so it can be suggested too.
    assert g.suggestions[0] == "cerebras/llama-4-70b"
    assert set(g.suggestions) == {
        "cerebras/llama-4-70b",
        "cerebras/qwen-3.8-27b",
        "cerebras/gpt-oss-120b",
    }


def test_suggestions_skip_models_already_in_those_aliases():
    """Exclude replacement leads already configured in the affected aliases."""
    catalog = Catalog(aliases={"smart": (CEREBRAS_OLD, CEREBRAS)})
    gone, _, _ = compare(catalog, {"cerebras": listing("cerebras", "gpt-oss-120b")}, {})
    assert gone[0].suggestions == []


def test_unreadable_list_never_reports_gone():
    """Avoid classifying existing models as retired when discovery failed."""
    failed = Listing("cerebras", error="HTTP 500")
    gone, new, _ = compare(CATALOG, {"cerebras": failed}, {"cerebras": ["x"]})
    assert gone == [] and new == {}


def test_new_is_against_last_week_and_first_run_is_a_baseline():
    """Use the first successful listing as a baseline and report later additions against it."""
    now = {"groq": listing("groq", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "new/model")}
    _, new, baseline = compare(CATALOG, now, previous={})
    assert new == {} and baseline == {"groq": 3}
    _, new, baseline = compare(CATALOG, now, {"groq": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]})
    assert new == {"groq": ["groq/new/model"]} and baseline == {}


def test_new_openrouter_models_count_only_when_free():
    """Limit newly discovered OpenRouter models to the documented free variants."""
    now = {
        "openrouter": listing(
            "openrouter",
            **{
                "google/gemma-4-31b-it:free": Listed("google/gemma-4-31b-it:free", True),
                "x/free:free": Listed("x/free:free", True),
                "x/paid": Listed("x/paid", False),
            },
        )
    }
    _, new, _ = compare(CATALOG, now, {"openrouter": ["google/gemma-4-31b-it:free"]})
    assert new == {"openrouter": ["openrouter/x/free:free"]}


def test_snapshot_keeps_last_week_for_providers_that_failed():
    """Retain the previous model listing for providers whose current request fails."""
    listings = {
        "groq": listing("groq", "b", "a"),
        "cerebras": Listing("cerebras", error="HTTP 500"),
    }
    snap = watch.snapshot(listings, {"cerebras": ["old"], "groq": ["z"]})
    assert snap == {"groq": ["a", "b"], "cerebras": ["old"]}


def test_guess_tier_trusts_only_the_providers_own_price_list():
    """Use published pricing only where it establishes a discovered model's tier."""
    assert watch.guess_tier(CATALOG, "openrouter", Listed("x:free", True)) == "free"
    assert watch.guess_tier(CATALOG, "openrouter", Listed("x", None)) == "paid"
    # Every groq entry in models.yaml is free, but a key's billing can't be seen from here.
    assert watch.guess_tier(CATALOG, "groq", Listed("x")) == "unknown"
    assert watch.guess_tier(CATALOG, "openai", Listed("x")) == "unknown"


def test_openrouter_free_needs_the_suffix_and_every_price_zero():
    """Require both the free variant suffix and zero prices across all listed units."""
    payload = {
        "data": [
            {"id": "a/b:free", "pricing": {"prompt": "0", "completion": "0", "request": "0"}},
            {"id": "a/c", "pricing": {"prompt": "0", "completion": "0"}},  # no :free suffix
            {"id": "a/d:free", "pricing": {"prompt": "0", "completion": "0", "request": "0.01"}},
        ]
    }
    got = parse_listing("openrouter", payload)
    assert got["a/b:free"].free is True
    assert got["a/c"].free is False and got["a/d:free"].free is False


def test_render_suggests_yaml_that_never_claims_no_train():
    """Render a verified fixture replacement conservatively as may-train."""
    report = watch.Report(
        date="2026-12-13",
        failing=[("cerebras/llama-3.3-70b", "FAIL not_found: model gone")],
        checked=3,
        gone=[
            watch.Gone(
                "cerebras/llama-3.3-70b",
                ["fast"],
                ["cerebras/llama-4-70b", "cerebras/qwen-3.8-27b"],
                status="gone",
            )
        ],
        new={"groq": ["groq/new/model"]},
        baseline={},
        unchecked={"mistral": "HTTP 401"},
        probes={
            "cerebras/llama-4-70b": Probe("FAIL rate_limited: busy", ""),
            "cerebras/qwen-3.8-27b": Probe("ok", "ok"),
            "groq/new/model": Probe("ok", "FAIL no_tool_call: answered in text"),
        },
        tiers={
            "cerebras/llama-4-70b": "free",
            "cerebras/qwen-3.8-27b": "free",
            "groq/new/model": "free",
        },
    )
    text = render(report)
    assert "**cerebras/llama-3.3-70b** (in fast)" in text
    assert "# fast: replace cerebras/llama-3.3-70b (gone)" in text
    # The suggestion that passed the probe wins over the closer name that failed.
    assert "- {model: cerebras/qwen-3.8-27b, tier: free, data: may-train, tools: true}" in text
    assert "- {model: groq/new/model, tier: free, data: may-train}" in text
    assert "no-train" not in text.split("```yaml")[1]
    assert "- mistral: `HTTP 401`" in text
    assert report.problems
    assert watch.summary(report).startswith("1 of 3 models failing, 1 gone, 1 new")


def test_full_run_finds_a_gone_model_and_probes_only_proven_free_ones(tmp_path, monkeypatch):
    """Done when: a model removed at a provider shows up as gone, with a suggested replacement.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    probed = []

    async def fake_check(entry, settings, timeout_s, tools=False, *, catalog):
        """Record attempted probes and inject model-not-found results for retired models.

        Args:
            entry: Catalog entry for the selected model.
            settings: Isolated gateway settings and temporary data paths.
            timeout_s: Timeout in seconds.
            tools: Whether to request a tool call.
            catalog: Model catalog used for routing.

        Returns:
            A typed fixture probe result.
        """
        probed.append((entry.model, tools))
        if entry.model in ("cerebras/llama-3.3-70b", OR_FREE.model):
            return watch.check.ProbeResult("FAIL not_found: gone", 5, "not_found")
        return watch.check.ProbeResult("ok", 5)

    monkeypatch.setattr(watch.check, "_check", fake_check)
    zero = {"prompt": "0", "completion": "0"}
    lists = {
        "api.cerebras.ai": {"data": [{"id": "gpt-oss-120b"}, {"id": "qwen-3.8-27b"}]},
        "api.groq.com": {"data": [{"id": "openai/gpt-oss-120b"}]},
        "openrouter.ai": {
            "data": [
                {"id": "google/gemma-5-27b-it:free", "pricing": zero},
                {"id": "google/gemma-5-pro", "pricing": {"prompt": "1"}},
            ]
        },
        "api.openai.com": {"data": [{"id": "gpt-mini-latest"}, {"id": "gpt-new-paid"}]},
    }

    def handler(request):
        """Return discovery metadata for the provider identified by the request host.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A fixture model list response.
        """
        return httpx.Response(200, json=lists[request.url.host])

    settings = Settings(
        _env_file=None,
        groq_api_key="g",
        cerebras_api_key="c",
        openrouter_api_key="o",
        openai_api_key="oa",
        hailiq_config_dir=tmp_path,
        hailiq_db_path=tmp_path / "hailiq.db",
    )
    previous = {"openai": ["gpt-mini-latest"]}

    async def go():
        """Build the weekly report using synthetic listing and probe inputs.

        Returns:
            The report and provider listings.
        """
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await watch.build_report(CATALOG, settings, previous, c, "2026-12-13")

    report, listings = asyncio.run(go())
    assert [g.model for g in report.gone] == ["cerebras/llama-3.3-70b", OR_FREE.model]
    assert "cerebras/qwen-3.8-27b" in report.gone[0].suggestions  # a lead, not probed
    assert report.tiers["cerebras/qwen-3.8-27b"] == "unknown"
    assert report.new == {"openai": ["openai/gpt-new-paid"]}
    # Only configured free routes can be checked under a verified credential.
    assert not any(m.startswith("openai/") for m, _ in probed)
    assert not any(m.startswith("cerebras/qwen") for m, _ in probed)
    assert ("openrouter/google/gemma-5-27b-it:free", False) not in probed
    text = render(report)
    assert "lead: openrouter/google/gemma-5-27b-it:free" in text
    assert "lead: cerebras/qwen-3.8-27b (unknown; not probed)" in text
    snap = watch.snapshot(listings, previous)
    assert snap["openai"] == ["gpt-mini-latest", "gpt-new-paid"]


def test_tool_model_is_only_replaced_by_one_that_called_the_tool():
    """Suggest a replacement for a tool model only if the candidate passed a tool probe."""
    report = watch.Report(
        date="d",
        failing=[],
        checked=1,
        gone=[
            watch.Gone(
                "groq/old", ["agent"], ["groq/talks", "groq/calls"], needs_tools=True, status="gone"
            )
        ],
        new={},
        baseline={},
        unchecked={},
        probes={
            "groq/talks": Probe("ok", "FAIL no_tool_call: text"),
            "groq/calls": Probe("ok", "ok"),
        },
        tiers={"groq/talks": "free", "groq/calls": "free"},
    )
    text = render(report)
    assert "- {model: groq/calls, tier: free, data: may-train, tools: true}" in text
    assert "model: groq/talks" not in text


def test_nothing_proven_means_no_yaml():
    """Omit replacement YAML when no candidate passed a model probe."""
    report = watch.Report(
        date="d",
        failing=[],
        checked=1,
        gone=[watch.Gone("groq/old", ["fast"], ["groq/a"])],
        new={},
        baseline={},
        unchecked={},
        probes={"groq/a": Probe("FAIL rate_limited: busy", "")},
        tiers={"groq/a": "free"},
    )
    assert "```yaml" not in render(report)


def test_bad_provider_data_is_skipped_not_fatal():
    """Ignore invalid provider listing entries while retaining valid model IDs."""
    payload = {
        "data": [None, "x", {"id": "ok-model"}, {"id": "bad`id\n- {model: evil}"}, {"id": ""}]
    }
    assert list(parse_listing("groq", payload)) == ["ok-model"]
    assert parse_listing("groq", ["not", "a", "dict"]) == {}
    assert (
        parse_listing("gemini", {"models": [{"name": "models/g", "supportedGenerationMethods": 5}]})
        == {}
    )


def test_repeated_page_token_stops_paging():
    """Stop paginating when the provider repeats a next-page token."""
    calls = []

    def handler(request):
        """Return a Gemini response with a repeated pagination token.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            The repeated-token test response.
        """
        calls.append(request)
        return httpx.Response(200, json={"models": [], "nextPageToken": "same"})

    async def go():
        """Read the Gemini listing when pagination repeats.

        Returns:
            The normalized listing returned after stopping pagination.
        """
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await watch.fetch_listing("gemini", "k", c)

    asyncio.run(go())
    assert len(calls) == 2


def test_damaged_snapshot_starts_over(tmp_path):
    """Use a fresh baseline if the previous discovery snapshot cannot be decoded.

    Args:
        tmp_path: Temporary test directory.
    """
    state = tmp_path / "model-lists.json"
    state.write_text('{"groq": ["a", ')
    previous, note = watch.load_previous(state)
    assert previous == {} and "damaged" in note
    state.write_text('{"groq": "not-a-list"}')
    assert watch.load_previous(state)[0] == {}


def test_main_writes_the_report_and_the_snapshot(tmp_path, monkeypatch):
    """Publish the weekly Markdown report and discovery snapshot in the data directory.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    (tmp_path / "models.yaml").write_text(
        "aliases:\n  fast:\n    - { model: groq/m1, tier: free, data: no-train }\n"
    )
    settings = Settings(
        _env_file=None, hailiq_config_dir=tmp_path, hailiq_db_path=tmp_path / "data" / "hailiq.db"
    )

    async def fake_check(entry, settings, timeout_s, tools=False, *, catalog):
        """Simulate an unconfigured credential without performing a network probe.

        Args:
            entry: Catalog entry for the selected model.
            settings: Isolated gateway settings and temporary data paths.
            timeout_s: Timeout in seconds.
            tools: Whether to request a tool call.
            catalog: Model catalog used for routing.

        Returns:
            A typed no-key result.
        """
        return watch.check.ProbeResult("no key set", outcome="no_key")

    monkeypatch.setattr(watch.check, "_check", fake_check)
    code = asyncio.run(watch._main(settings))
    assert code == 1  # the model failed its probe
    reports = list((tmp_path / "data" / "reports").glob("models-*.md"))
    assert len(reports) == 1
    assert "- groq: `no key set`" in reports[0].read_text()
    assert json.loads((tmp_path / "data" / "model-lists.json").read_text()) == {}
    shown = latest(tmp_path / "data")  # what the dashboard reads
    assert shown.text == reports[0].read_text() and not shown.overdue
    assert shown.results.problems and shown.results.checked == 1
    assert shown.results.failing == [("groq/m1", "no key set")]
    assert shown.results.unchecked == [("groq", "no key set")]


@pytest.mark.parametrize("failure", ["not_found", "rate_limited", "timeout"])
def test_unlisted_models_need_model_not_found_evidence(tmp_path, monkeypatch, failure):
    """Confirm retirement only when an unlisted model returns model-not-found.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        failure: Failure path selected for this test case.
    """

    async def fake_check(entry, settings, timeout_s, tools=False, *, catalog):
        """Return the selected outcome for the unlisted model and success for its peers.

        Args:
            entry: Catalog entry for the selected model.
            settings: Isolated gateway settings and temporary data paths.
            timeout_s: Timeout in seconds.
            tools: Whether to request a tool call.
            catalog: Model catalog used for routing.

        Returns:
            A typed status used to classify retirement.
        """
        if entry.model == CEREBRAS_OLD.model:
            return watch.check.ProbeResult(f"FAIL {failure}: fixture", 5, failure)
        return watch.check.ProbeResult("ok", 5)

    monkeypatch.setattr(watch.check, "_check", fake_check)
    lists = {
        "api.cerebras.ai": {"data": [{"id": "gpt-oss-120b"}]},  # CEREBRAS_OLD not listed
        "api.groq.com": {"data": [{"id": "something-else"}]},  # GROQ not listed, but answers
        "openrouter.ai": {
            "data": [
                {"id": "google/gemma-4-31b-it:free", "pricing": {"prompt": "0", "completion": "0"}}
            ]
        },
        "api.openai.com": {"data": [{"id": "gpt-5"}]},  # the paid alias isn't listed
    }
    settings = Settings(
        _env_file=None,
        groq_api_key="g",
        cerebras_api_key="c",
        openrouter_api_key="o",
        openai_api_key="oa",
        hailiq_config_dir=tmp_path,
        hailiq_db_path=tmp_path / "h.db",
    )

    async def go():
        """Build the report from mocked missing listings and typed probe results.

        Returns:
            The model report and fresh listings.
        """
        transport = httpx.MockTransport(lambda r: httpx.Response(200, json=lists[r.url.host]))
        async with httpx.AsyncClient(transport=transport) as c:
            return await watch.build_report(CATALOG, settings, {}, c, "2026-12-14")

    report, _ = asyncio.run(go())
    confirmed = failure == "not_found"
    status = {g.model: g.status for g in report.gone}
    assert status == {
        CEREBRAS_OLD.model: "gone" if confirmed else "unconfirmed",
        GROQ.model: "answers",
        OPENAI.model: "not_probed",
    }
    assert [g.model for g in report.really_gone] == ([CEREBRAS_OLD.model] if confirmed else [])
    text = render(report)
    gone_section = text.split("## Gone at the provider")[1].split("##")[0]
    assert (CEREBRAS_OLD.model in gone_section) == confirmed
    assert (f"replace {CEREBRAS_OLD.model}" in text) == confirmed
    assert OPENAI.model not in gone_section and GROQ.model not in gone_section
    assert f"{GROQ.model} (in " in text and "still answers" in text
    assert "hailiq-check-models --include-paid --alias fast" in text
    assert "replace openai/" not in text and "replace groq/" not in text
    s = watch.summary(report)
    assert f"{int(confirmed)} gone" in s and "1 paid not listed (check by hand)" in s
    assert f"Gone: {OPENAI.model}" not in s


def test_only_unlisted_answers_and_paid_mean_no_alert():
    """Avoid warning about responsive aliases and unprobed paid models absent from discovery."""
    report = watch.Report(
        date="d",
        failing=[],
        checked=1,
        gone=[
            watch.Gone("openai/gpt-mini-latest", ["fast"], [], status="not_probed"),
            watch.Gone("groq/alias-latest", ["fast"], [], status="answers"),
        ],
        new={},
        baseline={},
        unchecked={},
        probes={},
        tiers={},
    )
    assert report.problems is False


@pytest.mark.parametrize(
    "outcome, tools_only, needs_attention",
    [
        ("rate_limited", False, False),
        ("rate_limited", True, False),
        ("provider_error", False, False),
        ("timeout", False, False),
        ("not_found", False, True),
        ("auth_failed", False, True),
        ("bad_request", False, True),
        ("tool_failed", True, True),
    ],
)
def test_only_a_model_that_is_down_needs_attention(
    settings, monkeypatch, outcome, tools_only, needs_attention
):
    """List busy, erroring and slow models without raising the alert.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        outcome: Typed failure returned by the probe.
        tools_only: Whether the model answers and only its tool probe fails.
        needs_attention: Whether the failure should raise the alert.
    """

    async def fake_check(entry, settings, timeout_s, tools=False, *, catalog):
        """Fail the selected probe with the parameterized outcome.

        Args:
            entry: Catalog entry for the selected model.
            settings: Isolated gateway settings and temporary data paths.
            timeout_s: Timeout in seconds.
            tools: Whether to request a tool call.
            catalog: Model catalog used for routing.

        Returns:
            A typed fixture probe result.
        """
        if tools_only and not tools:
            return watch.check.ProbeResult("ok", 5)
        return watch.check.ProbeResult(f"FAIL {outcome}: fixture", 5, outcome)

    async def go():
        """Build a report for one tool-tagged model.

        Returns:
            The report and provider listings.
        """
        transport = httpx.MockTransport(lambda r: httpx.Response(500))
        async with httpx.AsyncClient(transport=transport) as c:
            catalog = Catalog(aliases={"fast": (GROQ,)})
            return await watch.build_report(catalog, settings, {}, c, "d")

    monkeypatch.setattr(watch.check, "_check", fake_check)
    report, _ = asyncio.run(go())
    data = watch.results(report, watch.datetime.now(watch.UTC))
    assert report.problems is needs_attention
    assert [f["model"] for f in data["failing"]] == ([GROQ.model] if needs_attention else [])
    assert [f["model"] for f in data["temporary"]] == ([] if needs_attention else [GROQ.model])
    assert ("1 temporarily unavailable" in watch.summary(report)) is not needs_attention
    assert ("## Temporarily unavailable" in render(report)) is not needs_attention


def test_temporary_failure_on_three_check_days_in_a_row_needs_attention(tmp_path):
    """Count check days, not runs, and start over after a pass.

    Args:
        tmp_path: Temporary test directory.
    """

    def run(day, *busy):
        """Save one run's results as the weekly job does.

        Args:
            day: Date of the run.
            *busy: Models that failed temporarily.

        Returns:
            Whether the run needs attention.
        """
        report = watch.Report(day, [], 2, [], {}, {}, {}, {}, {}, [], [(m, "busy") for m in busy])
        watch.flag_repeats(report, tmp_path)
        data = json.dumps(watch.results(report, watch.datetime.now(watch.UTC)))
        (tmp_path / f"models-{day}.json").write_text(data)
        return report.problems

    assert not run("2026-12-07", "a")
    assert not run("2026-12-14", "a", "b")
    assert not run("2026-12-14", "a", "b")  # the button, same day
    assert not run("2026-12-14", "a", "b")
    assert run("2026-12-21", "a")  # third day for a; b passed
    assert run("2026-12-21", "a")
    assert not run("2026-12-28", "b")  # a passed, b starts over
    assert not run("2027-01-04", "a", "b")
    (tmp_path / "models-2027-01-04.json").write_text('{"temporary_days": []}')
    assert not run("2027-01-11", "a", "b")
