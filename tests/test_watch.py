import asyncio
import json

import httpx
import pytest

from hailiq import watch
from hailiq.catalog import Catalog, ModelEntry
from hailiq.config import Settings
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
    lst = Listing(provider)
    lst.models = {i: Listed(i) for i in ids}
    lst.models.update(listed)
    return lst


def test_parse_openai_style_list():
    payload = {"data": [{"id": "qwen-3.8-27b"}, {"id": "gpt-oss-120b"}, {"object": "model"}]}
    assert set(parse_listing("cerebras", payload)) == {"qwen-3.8-27b", "gpt-oss-120b"}


def test_parse_openrouter_reads_price_and_tools():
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
    payload = {
        "models": [
            {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/text-embedding-9", "supportedGenerationMethods": ["embedContent"]},
        ]
    }
    assert list(parse_listing("gemini", payload)) == ["gemini-3.5-flash"]


def test_fetch_sends_the_key_and_pages_gemini():
    seen = []

    def handler(request):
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
    async def go():
        transport = httpx.MockTransport(lambda r: response)
        async with httpx.AsyncClient(transport=transport) as c:
            return await watch.fetch_listing("groq", "k", c)

    assert asyncio.run(go()).error == error


def test_gone_model_gets_same_provider_suggestions():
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
    catalog = Catalog(aliases={"smart": (CEREBRAS_OLD, CEREBRAS)})
    gone, _, _ = compare(catalog, {"cerebras": listing("cerebras", "gpt-oss-120b")}, {})
    assert gone[0].suggestions == []


def test_unreadable_list_never_reports_gone():
    failed = Listing("cerebras", error="HTTP 500")
    gone, new, _ = compare(CATALOG, {"cerebras": failed}, {"cerebras": ["x"]})
    assert gone == [] and new == {}


def test_new_is_against_last_week_and_first_run_is_a_baseline():
    now = {"groq": listing("groq", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "new/model")}
    _, new, baseline = compare(CATALOG, now, previous={})
    assert new == {} and baseline == {"groq": 3}
    _, new, baseline = compare(CATALOG, now, {"groq": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]})
    assert new == {"groq": ["groq/new/model"]} and baseline == {}


def test_new_openrouter_models_count_only_when_free():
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
    listings = {
        "groq": listing("groq", "b", "a"),
        "cerebras": Listing("cerebras", error="HTTP 500"),
    }
    snap = watch.snapshot(listings, {"cerebras": ["old"], "groq": ["z"]})
    assert snap == {"groq": ["a", "b"], "cerebras": ["old"]}


def test_guess_tier_trusts_only_the_providers_own_price_list():
    assert watch.guess_tier(CATALOG, "openrouter", Listed("x:free", True)) == "free"
    assert watch.guess_tier(CATALOG, "openrouter", Listed("x", None)) == "paid"
    # Every groq entry in models.yaml is free, but a key's billing can't be seen from here.
    assert watch.guess_tier(CATALOG, "groq", Listed("x")) == "unknown"
    assert watch.guess_tier(CATALOG, "openai", Listed("x")) == "unknown"


def test_openrouter_free_needs_the_suffix_and_every_price_zero():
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
    report = watch.Report(
        date="2026-12-13",
        failing=[("cerebras/llama-3.3-70b", "FAIL not_found: model gone")],
        checked=3,
        gone=[
            watch.Gone(
                "cerebras/llama-3.3-70b",
                ["fast"],
                ["cerebras/llama-4-70b", "cerebras/qwen-3.8-27b"],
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
    """Done when: a model removed at a provider shows up as gone, with a suggested replacement."""
    probed = []

    async def fake_check(entry, settings, timeout_s, tools=False):
        probed.append((entry.model, tools))
        if entry.model in ("cerebras/llama-3.3-70b", OR_FREE.model):
            return "FAIL not_found: gone", 5
        return "ok", 5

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
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await watch.build_report(CATALOG, settings, previous, c, "2026-12-13")

    report, listings = asyncio.run(go())
    assert [g.model for g in report.gone] == ["cerebras/llama-3.3-70b", OR_FREE.model]
    assert "cerebras/qwen-3.8-27b" in report.gone[0].suggestions  # a lead, not probed
    assert report.tiers["cerebras/qwen-3.8-27b"] == "unknown"
    assert report.new == {"openai": ["openai/gpt-new-paid"]}
    # Only models in models.yaml tagged free, and suggestions OpenRouter proves free, are
    # probed. Nothing at OpenAI, nothing "unknown".
    assert not any(m.startswith("openai/") for m, _ in probed)
    assert not any(m.startswith("cerebras/qwen") for m, _ in probed)
    assert ("openrouter/google/gemma-5-27b-it:free", False) in probed
    text = render(report)
    assert "# fast: replace openrouter/google/gemma-4-31b-it:free (gone)" in text
    assert "- {model: 'openrouter/google/gemma-5-27b-it:free', tier: free, data: may-train" in text
    assert "replace cerebras/llama-3.3-70b" not in text  # leads only: nothing proven
    assert "lead: cerebras/qwen-3.8-27b (unknown; not probed)" in text
    snap = watch.snapshot(listings, previous)
    assert snap["openai"] == ["gpt-mini-latest", "gpt-new-paid"]


def test_tool_model_is_only_replaced_by_one_that_called_the_tool():
    report = watch.Report(
        date="d",
        failing=[],
        checked=1,
        gone=[watch.Gone("groq/old", ["agent"], ["groq/talks", "groq/calls"], needs_tools=True)],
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
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"models": [], "nextPageToken": "same"})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await watch.fetch_listing("gemini", "k", c)

    asyncio.run(go())
    assert len(calls) == 2


def test_damaged_snapshot_starts_over(tmp_path):
    state = tmp_path / "model-lists.json"
    state.write_text('{"groq": ["a", ')
    previous, note = watch.load_previous(state)
    assert previous == {} and "damaged" in note
    state.write_text('{"groq": "not-a-list"}')
    assert watch.load_previous(state)[0] == {}


def test_main_writes_the_report_and_the_snapshot(tmp_path, monkeypatch):
    (tmp_path / "models.yaml").write_text(
        "aliases:\n  fast:\n    - { model: groq/m1, tier: free, data: no-train }\n"
    )
    settings = Settings(
        _env_file=None, hailiq_config_dir=tmp_path, hailiq_db_path=tmp_path / "data" / "hailiq.db"
    )

    async def fake_check(entry, settings, timeout_s, tools=False):
        return "no key set", 0

    monkeypatch.setattr(watch.check, "_check", fake_check)
    code = asyncio.run(watch._main(settings))
    assert code == 1  # the model failed its probe
    reports = list((tmp_path / "data" / "reports").glob("models-*.md"))
    assert len(reports) == 1
    assert "- groq: `no key set`" in reports[0].read_text()
    assert json.loads((tmp_path / "data" / "model-lists.json").read_text()) == {}


def test_unlisted_models_that_answer_or_are_paid_are_not_gone(tmp_path, monkeypatch):
    """A provider's list can leave out IDs that still work (aliases like `*-latest`).
    A free model that answers its probe is fine; a paid one can't be probed, so it is a
    manual check. Only an unlisted model that fails its probe is gone and alerts."""

    async def fake_check(entry, settings, timeout_s, tools=False):
        return ("FAIL not_found: gone", 5) if entry.model == CEREBRAS_OLD.model else ("ok", 5)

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
        transport = httpx.MockTransport(lambda r: httpx.Response(200, json=lists[r.url.host]))
        async with httpx.AsyncClient(transport=transport) as c:
            return await watch.build_report(CATALOG, settings, {}, c, "2026-12-14")

    report, _ = asyncio.run(go())
    status = {g.model: g.status for g in report.gone}
    assert status == {
        CEREBRAS_OLD.model: "gone",
        GROQ.model: "answers",
        OPENAI.model: "not_probed",
    }
    assert [g.model for g in report.really_gone] == [CEREBRAS_OLD.model]
    text = render(report)
    gone_section = text.split("## Gone at the provider")[1].split("##")[0]
    assert CEREBRAS_OLD.model in gone_section
    assert OPENAI.model not in gone_section and GROQ.model not in gone_section
    assert f"{GROQ.model} (in " in text and "still answers" in text
    assert "hailiq-check-models --include-paid --alias fast" in text
    assert "replace openai/" not in text and "replace groq/" not in text
    s = watch.summary(report)
    assert "1 gone" in s and "1 paid not listed (check by hand)" in s
    assert f"Gone: {OPENAI.model}" not in s


def test_only_unlisted_answers_and_paid_mean_no_alert():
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
