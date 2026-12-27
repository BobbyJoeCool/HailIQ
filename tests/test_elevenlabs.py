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

from .conftest import ELEVEN, ELEVEN_PLAN, ELEVEN_REPLY, GOOD_KEY, auth, caller, err
from .test_catalog import PRIVATE_MODELS, needs_private_models

URL = "/v1/audio/transcriptions"
RESET = int(datetime(2027, 1, 10, tzinfo=UTC).timestamp())


def wav(seconds: float, rate: int = 8000) -> bytes:
    """Generate a silent fixture upload with a known duration.

    Args:
        seconds: Duration in seconds
        rate: Sample rate in hertz.

    Returns:
        WAV bytes for the test audio file.
    """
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
        """Set the fixture account's credit counters and HTTP behavior.

        Args:
            limit: Monthly credit limit
            used: Already consumed credits
            status: HTTP status returned by the stub.
        """
        self.limit, self.used, self.status = limit, used, status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Return synthetic ElevenLabs credit data and capture its HTTP request.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            The subscription or character usage response.
        """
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
    """Attach a fake ElevenLabs credit account to the gateway.

    Args:
        client: HTTP client used for the operation.

    Returns:
        The simulated account object.
    """
    acct = ElevenLabsAccount()
    client.app.state.gateway.http = lambda: httpx.AsyncClient(transport=httpx.MockTransport(acct))
    return acct


def post(client, seconds=30.0, data=None, content=None, key=GOOD_KEY):
    """Upload fixture audio to the transcription endpoint using the selected alias and options.

    Args:
        client: HTTP client used for the operation.
        seconds: Generated duration when content is omitted
        data: Multipart field overrides
        content: Optional raw upload bytes
        key: App key used to authenticate.

    Returns:
        The transcription response.
    """
    data = {"model": "scribe", **(data or {})}
    audio = content if content is not None else wav(seconds)
    return client.post(URL, data=data, files={"file": ("call.wav", audio)}, headers=auth(key))


# --- speakers and shape --------------------------------------------------------------------


def test_diarized_reply_has_speakers_on_words_and_segments(client, transcriber, account):
    """Carry speaker labels through normalized word and segment timestamps.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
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
    """Omit speaker annotations when diarization is disabled.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    body = post(
        client, data={"response_format": "verbose_json", "timestamp_granularities[]": "word"}
    ).json()
    assert all("speaker" not in w for w in body["words"])
    call = transcriber.calls[0]
    assert call["diarize"] == "false"
    assert "num_speakers" not in call


def test_elevenlabs_call_sends_its_own_fields_only(client, transcriber, account):
    """Forward the supported ElevenLabs speech options without leaking Groq-specific fields.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    post(
        client,
        data={"diarize": "true", "num_speakers": "3", "language": "en"},
    )
    call = transcriber.calls[0]
    assert call["model"] == "elevenlabs/scribe-a"
    assert call["api_key"] == "el-test"
    assert (call["diarize"], call["num_speakers"], call["tag_audio_events"]) == ("true", 3, "false")
    assert call["language"] == "en"
    # Groq's adapter extras must not reach ElevenLabs.
    assert "prompt" not in call and "extra_body" not in call and "response_format" not in call


def test_diarization_rejects_whisper_and_prompt_rejects_scribe(client, transcriber):
    """Reject unsupported options before any provider upload.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    for fields in (
        {"model": "whisper", "diarize": "true"},
        {"model": "scribe", "prompt": "Kenobi"},
    ):
        response = post(client, data=fields)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "audio_options_unavailable"
    assert not transcriber.calls


def test_diarization_selects_only_compatible_fallback(client, transcriber, account):
    """Skip Whisper when the caller needs labels and a speaker count.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    response = post(
        client, data={"model": "whisper-then-scribe", "diarize": "true", "num_speakers": "2"}
    )
    assert response.status_code == 200
    assert [call["model"] for call in transcriber.calls] == [ELEVEN.model]
    assert transcriber.calls[0]["num_speakers"] == 2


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
    """Reject invalid diarization and speaker counts before upload.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
        data: Input data to normalize.
    """
    r = post(client, data=data)
    assert r.status_code == 400
    assert transcriber.calls == []


def test_log_has_measured_audio_seconds_and_no_text(client, transcriber, account, ledger):
    """Log measured audio duration without storing transcript or upload contents.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
        ledger: Isolated SQLite ledger used for the test records.
    """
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
    """Admit a file that fits within the remaining credits after the configured reserve.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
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
    """Return HTTP 402 before sending audio that exceeds the available credit budget.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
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
    """Hold a completed upload's estimated credits while provider usage catches up.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    account.used = 9_800
    assert post(client, 120.0).status_code == 200  # holds 120 until the stats catch up
    assert post(client, 60.0).status_code == 402  # 140 - 120 = 20 left, needs 60
    assert len(transcriber.calls) == 1


def test_upload_refused_up_front_frees_its_credits(client, transcriber, account):
    """Release a credit hold when the provider refuses the upload before work.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    account.used = 9_800
    transcriber.fail("elevenlabs/scribe-a", err(litellm.RateLimitError, "elevenlabs/scribe-a"))
    assert post(client, 120.0).status_code == 503
    client.app.state.gateway.cooldowns.blocked = lambda key: False  # skip the cooldown
    transcriber.script.clear()
    assert post(client, 120.0).status_code == 200  # nothing was used, so nothing held


def test_credits_unreadable_means_nothing_sent(client, transcriber, account):
    """Skip provider uploads when the available credits cannot be checked.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    account.status = 500
    r = post(client)
    assert r.status_code == 503
    assert r.json()["error"]["attempts"] == [
        {"model": "elevenlabs/scribe-a", "outcome": "credit_check_failed"}
    ]
    assert transcriber.calls == []


def test_rejected_key_on_usage_cools_the_provider_down(client, transcriber, account):
    """Cool down ElevenLabs after the credit endpoint rejects its credential.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    account.status = 401
    post(client)
    assert client.app.state.gateway.cooldowns.blocked("provider:elevenlabs")
    assert transcriber.calls == []


def test_unreadable_audio_is_400_for_elevenlabs_but_fine_for_groq(client, transcriber, account):
    """Require a readable duration for ElevenLabs credit checks.

    With Groq, send the file and let the provider validate it.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    r = post(client, content=b"not audio at all" * 10)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "audio_unreadable"
    assert account.requests == [] and transcriber.calls == []
    r = post(client, data={"model": "whisper"}, content=b"not audio at all" * 10)
    assert r.status_code == 200  # Groq has no credit check, so nothing to measure


def test_groq_first_alias_never_checks_elevenlabs_credits(client, transcriber, account):
    """Avoid an ElevenLabs balance lookup when the first Groq attempt succeeds.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        account: Mock ElevenLabs account and usage HTTP handler.
    """
    r = post(client, data={"model": "whisper-then-scribe"})
    assert r.json()["model"] == "groq/whisper-a"
    assert account.requests == []


# --- credits.py --------------------------------------------------------------------------------


def test_month_before_handles_short_months():
    """Clamp calendar arithmetic correctly when the previous month has fewer days."""

    def ts(*d):
        """Create a UTC timestamp for calendar boundary assertions.

        Args:
            *d: Calendar components passed to datetime.

        Returns:
            The corresponding Unix time.
        """
        return datetime(*d, tzinfo=UTC).timestamp()

    assert credits.month_before(ts(2027, 3, 31)) == ts(2027, 2, 28)
    assert credits.month_before(ts(2027, 1, 5)) == ts(2026, 12, 5)


def test_usage_takes_the_larger_of_stats_and_character_count():
    """Use the higher charge shown by product statistics or subscription data."""

    def answer(request):
        """Return fixture usage totals for the requested ElevenLabs endpoint.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A synthetic subscription or character statistics response.
        """
        if request.url.path.endswith("subscription"):
            return httpx.Response(200, json={"character_limit": 1000, "character_count": 700})
        return httpx.Response(200, json={"usage": {"STT": [100.4]}})

    async def run():
        """Run the credit reader against the mocked usage endpoints.

        Returns:
            The computed usage totals.
        """
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
            return await credits.elevenlabs_usage(c, "k", datetime(2026, 12, 15).timestamp())

    usage = asyncio.run(run())
    assert (usage.used, usage.remaining, usage.resets) == (700, 300, None)


@pytest.mark.parametrize("stats", [{"usage": "nope"}, {}, {"usage": {"STT": ["x"]}}])
def test_malformed_usage_is_a_failed_check(stats):
    """Treat unrecognized provider usage payloads as failed credit checks.

    Args:
        stats: Simulated provider usage statistics.
    """

    def answer(request):
        """Return malformed usage data from the simulated provider.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A synthetic HTTP response with invalid usage fields.
        """
        if request.url.path.endswith("subscription"):
            return httpx.Response(200, json={"character_limit": 1000})
        return httpx.Response(200, json=stats)

    async def run():
        """Read the mocked malformed provider usage response.

        Raises:
            CheckFailed: The invalid provider payload is refused.
        """
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
            await credits.elevenlabs_usage(c, "k", 0)

    with pytest.raises(credits.CheckFailed):
        asyncio.run(run())


def test_estimate_rounds_up():
    """Round estimated audio usage up to a whole provider credit."""
    assert credits.estimate(CreditPlan(66.7), 60) == 67
    assert credits.reserve_credits(ELEVEN_PLAN) == 60


def test_long_single_speaker_segment_ends_at_a_sentence():
    """Split long same-speaker transcription segments at a sentence boundary."""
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
    """Build a catalog fixture with the supplied provider and audio model entries.

    Args:
        providers: Provider data and credit plans
        transcription: Transcription model ID under test.

    Returns:
        A catalog mapping for parser validation tests.
    """
    return {
        "providers": providers,
        "aliases": {"fast": [{"model": "groq/c", "tier": "free", "data": "no-train"}]},
        "transcription": transcription,
    }


SCRIBE = {"scribe": [{"model": "elevenlabs/s", "tier": "free"}]}


@needs_private_models
def test_private_scribe_alias_is_elevenlabs_only_with_a_plan():
    """Check that the catalog's Scribe alias uses ElevenLabs and a credit plan."""
    from hailiq.catalog import load_catalog

    catalog = load_catalog(PRIVATE_MODELS)
    assert {e.provider for e in catalog.transcription["scribe"]} == {"elevenlabs"}
    assert catalog.credit_plans["elevenlabs"].credits_per_minute > 0
    assert all(e.tier == "free" for e in catalog.transcription["scribe"])


def test_elevenlabs_plan_parses():
    """Load the transcription credit rate and reserve from the provider configuration."""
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
    """Reject invalid provider credit plans during catalog parsing.

    Args:
        providers: Provider setup to validate.
        message: Message submitted in this case.
    """
    with pytest.raises(CatalogError, match=message):
        parse_catalog(catalog_with(providers, SCRIBE))


# --- the wire ----------------------------------------------------------------------------------


def test_litellm_sends_elevenlabs_fields_and_keeps_speakers(monkeypatch):
    """The real LiteLLM path to ElevenLabs on a mock transport.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    seen: dict = {}

    async def elevenlabs(self, request: httpx.Request) -> httpx.Response:
        """Inspect the SDK's multipart parameters and return scripted speaker data.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            The synthetic provider transcription response.
        """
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
    response = asyncio.run(transcribe.call(ELEVEN, audio, caller("el-test")))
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
    """Create a gateway client with a short transcription deadline.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.

    Returns:
        The in-process test client.
    """
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from hailiq.cooldown import Cooldowns
    from hailiq.main import create_app

    from .conftest import CATALOG

    catalog = replace(CATALOG, transcription_timeout_seconds=1.5)
    return TestClient(create_app(settings, registry, catalog, ledger, Cooldowns(clock)))


def slow_reader(delay):
    """Build a simulated credit reader that delays its response.

    Args:
        delay: Delay in seconds before returning credit usage.

    Returns:
        An async reader for a provider credit check.
    """

    async def read(client, key, now):
        """Delay the simulated provider usage read.

        Args:
            client: Mock HTTP client passed to the credit reader
            key: Fixture provider credential
            now: Test clock time passed to the reader.

        Returns:
            Fixture usage totals after the configured delay.
        """
        await asyncio.sleep(delay)
        return credits.Usage(used=0, limit=10_000, resets=None)

    return read


def test_slow_credit_check_ends_at_the_deadline_without_uploading(
    short_client, transcriber, monkeypatch
):
    """Cancel a slow credit check once the transcription deadline expires and skip upload.

    Args:
        short_client: Gateway client with a shortened transcription deadline.
        transcriber: Stub transcription provider with an upload history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    monkeypatch.setitem(credits.READERS, "elevenlabs", slow_reader(5))
    r = post(short_client)
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "deadline_exceeded"
    assert transcriber.calls == []
    assert short_client.app.state.gateway.credits.held.get("elevenlabs", 0) == 0


def test_check_that_leaves_no_time_releases_its_hold(short_client, transcriber, monkeypatch):
    """Release the credit reservation if admission consumes the remaining upload time.

    Args:
        short_client: Gateway client with a shortened transcription deadline.
        transcriber: Stub transcription provider with an upload history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    monkeypatch.setitem(credits.READERS, "elevenlabs", slow_reader(0.8))  # leaves < 1 s
    r = post(short_client)
    assert r.status_code == 504
    assert transcriber.calls == []
    assert short_client.app.state.gateway.credits.held.get("elevenlabs", 0) == 0


def test_upload_gets_only_the_time_left_after_the_check(client, transcriber, monkeypatch):
    """Subtract the credit check time from the timeout sent to the provider.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    monkeypatch.setitem(credits.READERS, "elevenlabs", slow_reader(0.3))
    assert post(client).status_code == 200
    assert transcriber.calls[0]["timeout"] <= 300 - 0.3


def test_waiting_for_the_lock_times_out_with_nothing_held():
    """Apply the credit admission deadline while waiting for another request's lock."""
    guard = credits.CreditGuard()

    async def run():
        """Hold the credit guard lock while a competing admission hits its deadline."""
        await guard._lock.acquire()  # another upload's check is running
        with pytest.raises(TimeoutError):
            await guard.hold("elevenlabs", ELEVEN_PLAN, 60, "k", None, timeout_s=0.05)
        guard._lock.release()
        assert not guard._lock.locked()

    asyncio.run(run())
    assert guard.held == {}
