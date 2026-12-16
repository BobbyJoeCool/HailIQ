"""ElevenLabs Scribe through /v1/audio/transcriptions: speakers, the credit check, the wire."""

import asyncio
import io
import re
import sqlite3
import wave
from datetime import UTC, datetime

import httpx
import litellm
import pytest

from hailiq import credits, transcribe
from hailiq.catalog import CatalogError, CreditPlan, parse_catalog

from .conftest import ELEVEN, ELEVEN_PLAN, ELEVEN_REPLY, GOOD_KEY, auth, err

URL = "/v1/audio/transcriptions"
RESET = int(datetime(2027, 1, 10, tzinfo=UTC).timestamp())


def wav(seconds: float, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


class ElevenLabsAccount:
    """Answers HailIQ's two usage calls like ElevenLabs does."""

    def __init__(self, limit=10_000, used=0, status=200):
        self.limit, self.used, self.status = limit, used, status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": {"message": "no"}})
        if request.url.path.endswith("/user/subscription"):
            return httpx.Response(
                200,
                json={
                    "character_limit": self.limit,
                    "character_count": 0,
                    "next_character_count_reset_unix": RESET,
                },
            )
        if request.url.path.endswith("/usage/character-stats"):
            # every product's series counts: speech-to-text and text-to-speech
            return httpx.Response(200, json={"usage": {"STT": [self.used - 10], "TTS": [10]}})
        return httpx.Response(404)


@pytest.fixture
def account(client):
    acct = ElevenLabsAccount()
    client.app.state.gateway.http = lambda: httpx.AsyncClient(transport=httpx.MockTransport(acct))
    return acct


def post(client, seconds=30.0, data=None, content=None, key=GOOD_KEY):
    data = {"model": "scribe", **(data or {})}
    audio = content if content is not None else wav(seconds)
    return client.post(URL, data=data, files={"file": ("call.wav", audio)}, headers=auth(key))


# --- speakers and shape --------------------------------------------------------------------


def test_diarized_reply_has_speakers_on_words_and_segments(client, transcriber, account):
    r = post(
        client,
        10.0,
        {
            "diarize": "true",
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "elevenlabs/scribe-a"
    assert body["language"] == "eng"
    assert body["duration"] == 10.0  # measured from the file, not guessed from the words
    assert body["words"][:3] == [
        {"word": "Hello", "start": 0.0, "end": 0.4, "speaker": "speaker_0"},
        {"word": "there.", "start": 0.5, "end": 1.0, "speaker": "speaker_0"},
        {"word": "General", "start": 1.3, "end": 1.8, "speaker": "speaker_1"},
    ]
    assert all("(laughs)" not in w["word"] for w in body["words"])
    assert body["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "Hello there.", "speaker": "speaker_0"},
        {"id": 1, "start": 1.3, "end": 2.4, "text": "General Kenobi.", "speaker": "speaker_1"},
        # a pause of 1.6 s starts a new segment for the same speaker
        {"id": 2, "start": 4.0, "end": 5.1, "text": "You are a bold one.", "speaker": "speaker_1"},
    ]


def test_without_diarize_there_are_no_speakers(client, transcriber, account):
    body = post(
        client, data={"response_format": "verbose_json", "timestamp_granularities[]": "word"}
    ).json()
    assert all("speaker" not in w for w in body["words"])
    call = transcriber.calls[0]
    assert call["diarize"] == "false"
    assert "num_speakers" not in call


def test_elevenlabs_call_sends_its_own_fields_only(client, transcriber, account):
    post(
        client,
        data={"diarize": "true", "num_speakers": "3", "language": "en", "prompt": "Kenobi"},
    )
    call = transcriber.calls[0]
    assert call["model"] == "elevenlabs/scribe-a"
    assert call["api_key"] == "el-test"
    assert (call["diarize"], call["num_speakers"], call["tag_audio_events"]) == ("true", 3, "false")
    assert call["language"] == "en"
    # ElevenLabs takes no prompt, and Groq's extras must not reach it
    assert "prompt" not in call and "extra_body" not in call and "response_format" not in call


def test_groq_ignores_diarize(client, transcriber):
    body = post(
        client,
        data={"model": "whisper", "diarize": "true", "response_format": "verbose_json"},
    ).json()
    assert body["model"] == "groq/whisper-a"
    assert all("speaker" not in s for s in body["segments"])
    assert "diarize" not in transcriber.calls[0]


@pytest.mark.parametrize(
    "data",
    [
        {"diarize": "maybe"},
        {"num_speakers": "2"},  # needs diarize
        {"diarize": "true", "num_speakers": "0"},
        {"diarize": "true", "num_speakers": "33"},
        {"diarize": "true", "num_speakers": "two"},
        {"diarize": "true", "num_speakers": "²"},  # isdigit() but not int()
        {"diarize": "true", "num_speakers": "٣"},  # a non-ASCII digit
    ],
)
def test_bad_speaker_fields_are_400(client, transcriber, account, data):
    r = post(client, data=data)
    assert r.status_code == 400
    assert transcriber.calls == []


def test_log_has_measured_audio_seconds_and_no_text(client, transcriber, account, ledger):
    post(client, 12.0, {"diarize": "true"})
    with sqlite3.connect(ledger.path) as conn:
        row = conn.execute(
            "SELECT endpoint, alias, model_used, audio_seconds, status, cost_usd FROM requests"
        ).fetchone()
        dump = "\n".join(conn.iterdump())
    assert row == ("transcription", "scribe", "elevenlabs/scribe-a", 12.0, "ok", 0.0)
    assert "Kenobi" not in dump and "speaker_0" not in dump


# --- the credit check -----------------------------------------------------------------------


def test_file_that_fits_is_sent(client, transcriber, account):
    account.used = 9_800  # 200 left; minus the 60-credit reserve = 140 available
    r = post(client, 120.0)  # 2 minutes = 120 credits
    assert r.status_code == 200
    assert transcriber.models == ["elevenlabs/scribe-a"]
    # it read the billing month from the reset date one month back
    stats = next(q for q in account.requests if q.url.path.endswith("character-stats"))
    start = datetime(2026, 12, 10, tzinfo=UTC).timestamp() * 1000
    assert stats.url.params["start_unix"] == str(int(start))
    assert all(q.headers["xi-api-key"] == "el-test" for q in account.requests)


def test_file_that_wont_fit_is_402_before_upload(client, transcriber, account):
    account.used = 9_800
    r = post(client, 180.0)  # 3 minutes = 180 credits > 140 available
    assert r.status_code == 402
    error = r.json()["error"]
    assert error["code"] == "provider_credits_exhausted"
    assert error["type"] == "insufficient_quota"
    assert "180" in error["message"] and "140" in error["message"]
    assert "2027-01-10" in error["message"]
    assert error["attempts"] == [{"model": "elevenlabs/scribe-a", "outcome": "credits_exhausted"}]
    assert transcriber.calls == []


def test_finished_upload_keeps_its_credits_held(client, transcriber, account):
    account.used = 9_800
    assert post(client, 120.0).status_code == 200  # holds 120 until the stats catch up
    assert post(client, 60.0).status_code == 402  # 140 - 120 = 20 left, needs 60
    assert len(transcriber.calls) == 1


def test_upload_refused_up_front_frees_its_credits(client, transcriber, account):
    account.used = 9_800
    transcriber.fail("elevenlabs/scribe-a", err(litellm.RateLimitError, "elevenlabs/scribe-a"))
    assert post(client, 120.0).status_code == 503
    client.app.state.gateway.cooldowns.blocked = lambda key: False  # skip the cooldown
    transcriber.script.clear()
    assert post(client, 120.0).status_code == 200  # nothing was used, so nothing held


def test_credits_unreadable_means_nothing_sent(client, transcriber, account):
    account.status = 500
    r = post(client)
    assert r.status_code == 503
    assert r.json()["error"]["attempts"] == [
        {"model": "elevenlabs/scribe-a", "outcome": "credit_check_failed"}
    ]
    assert transcriber.calls == []


def test_rejected_key_on_usage_cools_the_provider_down(client, transcriber, account):
    account.status = 401
    post(client)
    assert client.app.state.gateway.cooldowns.blocked("provider:elevenlabs")
    assert transcriber.calls == []


def test_unreadable_audio_is_400_for_elevenlabs_but_fine_for_groq(client, transcriber, account):
    r = post(client, content=b"not audio at all" * 10)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "audio_unreadable"
    assert account.requests == [] and transcriber.calls == []
    r = post(client, data={"model": "whisper"}, content=b"not audio at all" * 10)
    assert r.status_code == 200  # Groq has no credit check, so nothing to measure


def test_groq_first_alias_never_checks_elevenlabs_credits(client, transcriber, account):
    r = post(client, data={"model": "whisper-then-scribe"})
    assert r.json()["model"] == "groq/whisper-a"
    assert account.requests == []


# --- credits.py --------------------------------------------------------------------------------


def test_month_before_handles_short_months():
    def ts(*d):
        return datetime(*d, tzinfo=UTC).timestamp()

    assert credits.month_before(ts(2027, 3, 31)) == ts(2027, 2, 28)
    assert credits.month_before(ts(2027, 1, 5)) == ts(2026, 12, 5)


def test_usage_takes_the_larger_of_stats_and_character_count():
    def answer(request):
        if request.url.path.endswith("subscription"):
            return httpx.Response(200, json={"character_limit": 1000, "character_count": 700})
        return httpx.Response(200, json={"usage": {"STT": [100.4]}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
            return await credits.elevenlabs_usage(c, "k", datetime(2026, 12, 15).timestamp())

    usage = asyncio.run(run())
    assert (usage.used, usage.remaining, usage.resets) == (700, 300, None)


@pytest.mark.parametrize("stats", [{"usage": "nope"}, {}, {"usage": {"STT": ["x"]}}])
def test_malformed_usage_is_a_failed_check(stats):
    def answer(request):
        if request.url.path.endswith("subscription"):
            return httpx.Response(200, json={"character_limit": 1000})
        return httpx.Response(200, json=stats)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
            await credits.elevenlabs_usage(c, "k", 0)

    with pytest.raises(credits.CheckFailed):
        asyncio.run(run())


def test_estimate_rounds_up():
    assert credits.estimate(CreditPlan(66.7), 60) == 67
    assert credits.reserve_credits(ELEVEN_PLAN) == 60


def test_long_single_speaker_segment_ends_at_a_sentence():
    words = []
    t = 0.0
    for i in range(40):
        words.append({"word": "word." if i == 35 else "word", "start": t, "end": t + 0.9})
        t += 1.0
    segments = transcribe.group_segments(words)
    assert len(segments) == 2
    assert segments[0]["end"] == pytest.approx(35.9)
    assert "speaker" not in segments[0]


# --- catalog ---------------------------------------------------------------------------------


def catalog_with(providers, transcription):
    return {
        "providers": providers,
        "aliases": {"fast": [{"model": "groq/c", "tier": "free", "data": "no-train"}]},
        "transcription": transcription,
    }


SCRIBE = {"scribe": [{"model": "elevenlabs/s", "tier": "free"}]}


def test_repo_scribe_alias_is_elevenlabs_only_with_a_plan():
    from hailiq.catalog import load_catalog

    from .test_catalog import REPO_MODELS

    catalog = load_catalog(REPO_MODELS)
    assert {e.provider for e in catalog.transcription["scribe"]} == {"elevenlabs"}
    assert catalog.credit_plans["elevenlabs"].credits_per_minute > 0
    assert all(e.tier == "free" for e in catalog.transcription["scribe"])


def test_elevenlabs_plan_parses():
    catalog = parse_catalog(
        catalog_with(
            {"elevenlabs": {"data": "may-train", "credits_per_minute": 50, "reserve_minutes": 2}},
            SCRIBE,
        )
    )
    assert catalog.credit_plans["elevenlabs"] == CreditPlan(50.0, 2.0)


@pytest.mark.parametrize(
    ("providers", "message"),
    [
        ({"elevenlabs": {"data": "may-train"}}, "needs a credit plan"),
        ({"elevenlabs": {"data": "may-train", "reserve_minutes": 1}}, "needs credits_per_minute"),
        ({"elevenlabs": {"data": "may-train", "credits_per_minute": 0}}, "above 0"),
        ({"elevenlabs": {"data": "may-train", "credits": 5}}, "unknown"),
        (
            {
                "elevenlabs": {"data": "may-train", "credits_per_minute": 5},
                "groq": {"data": "no-train", "credits_per_minute": 5},
            },
            "can't read its credits",
        ),
    ],
)
def test_bad_credit_plans_are_refused(providers, message):
    with pytest.raises(CatalogError, match=message):
        parse_catalog(catalog_with(providers, SCRIBE))


# --- the wire ----------------------------------------------------------------------------------


def test_litellm_sends_elevenlabs_fields_and_keeps_speakers(monkeypatch):
    """The real LiteLLM path to ElevenLabs on a mock transport."""
    seen: dict = {}

    async def elevenlabs(self, request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        body = await request.aread()
        seen["fields"] = dict(re.findall(rb'name="([^"]+)"\r\n\r\n([^\r]*)', body))
        return httpx.Response(200, json=ELEVEN_REPLY, request=request)

    from .conftest import _REAL_ATRANSCRIPTION

    monkeypatch.setattr(litellm, "atranscription", _REAL_ATRANSCRIPTION)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", elevenlabs)
    audio = transcribe.Audio("a.wav", wav(6.0), "verbose_json", diarize=True, num_speakers=2)
    audio.seconds()
    response = asyncio.run(transcribe.call(ELEVEN, audio, "el-test", 30))
    assert seen["url"] == "https://api.elevenlabs.io/v1/speech-to-text"
    assert seen["fields"] == {
        b"model_id": b"scribe-a",
        b"diarize": b"true",
        b"num_speakers": b"2",
        b"tag_audio_events": b"false",
    }
    data = transcribe.clean(response, ELEVEN, audio)
    assert data["words"][2] == {
        "word": "General",
        "start": 1.3,
        "end": 1.8,
        "speaker": "speaker_1",
    }
    assert data["duration"] == 6.0


# --- the credit check counts against the request's deadline ----------------------------------


@pytest.fixture
def short_client(settings, registry, ledger, clock):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from hailiq.cooldown import Cooldowns
    from hailiq.main import create_app

    from .conftest import CATALOG

    catalog = replace(CATALOG, transcription_timeout_seconds=1.5)
    return TestClient(create_app(settings, registry, catalog, ledger, Cooldowns(clock)))


def slow_reader(delay):
    async def read(client, key, now):
        await asyncio.sleep(delay)
        return credits.Usage(used=0, limit=10_000, resets=None)

    return read


def test_slow_credit_check_ends_at_the_deadline_without_uploading(
    short_client, transcriber, monkeypatch
):
    monkeypatch.setitem(credits.READERS, "elevenlabs", slow_reader(5))
    r = post(short_client)
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "deadline_exceeded"
    assert transcriber.calls == []
    assert short_client.app.state.gateway.credits.held.get("elevenlabs", 0) == 0


def test_check_that_leaves_no_time_releases_its_hold(short_client, transcriber, monkeypatch):
    monkeypatch.setitem(credits.READERS, "elevenlabs", slow_reader(0.8))  # leaves < 1 s
    r = post(short_client)
    assert r.status_code == 504
    assert transcriber.calls == []
    assert short_client.app.state.gateway.credits.held.get("elevenlabs", 0) == 0


def test_upload_gets_only_the_time_left_after_the_check(client, transcriber, monkeypatch):
    monkeypatch.setitem(credits.READERS, "elevenlabs", slow_reader(0.3))
    assert post(client).status_code == 200
    assert transcriber.calls[0]["timeout"] <= 300 - 0.3


def test_waiting_for_the_lock_times_out_with_nothing_held():
    guard = credits.CreditGuard()

    async def run():
        await guard._lock.acquire()  # another upload's check is running
        with pytest.raises(TimeoutError):
            await guard.hold("elevenlabs", ELEVEN_PLAN, 60, "k", None, timeout_s=0.05)
        guard._lock.release()
        assert not guard._lock.locked()

    asyncio.run(run())
    assert guard.held == {}
