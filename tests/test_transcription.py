"""POST /v1/audio/transcriptions: shape, limits, routing, logging. Providers are faked."""

import re
import sqlite3

import httpx
import litellm
import openai
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from hailiq import transcribe
from hailiq.cooldown import Cooldowns
from hailiq.main import create_app

from .conftest import CATALOG, GOOD_KEY, SCRIBE_KEY, TRANSCRIPT, WHISPER, auth, caller, err

AUDIO = b"RIFF\x00\x00\x00\x00WAVEfake-audio"
URL = "/v1/audio/transcriptions"


def post(client, data=None, files=None, key=GOOD_KEY, headers=None):
    """Send an authenticated multipart transcription request using fixture audio.

    Args:
        client: HTTP client used for the operation.
        data: Optional extra transcription fields
        files: Optional replacement multipart file map
        key: App credential
        headers: Additional routing headers.

    Returns:
        The transcription endpoint response.
    """
    files = files if files is not None else {"file": ("call.wav", AUDIO, "audio/wav")}
    data = {"model": "whisper", **(data or {})}
    return client.post(URL, data=data, files=files, headers=auth(key) | (headers or {}))


LOG_ROWS = "SELECT endpoint, alias, model_used, audio_seconds, status, error FROM requests"


def rows(ledger, sql=LOG_ROWS):
    """Execute a SQL assertion query in the fixture ledger.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        sql: SELECT statement used by the test.

    Returns:
        Query results in SQLite order.
    """
    with sqlite3.connect(ledger.path) as conn:
        return conn.execute(sql).fetchall()


# --- shape -------------------------------------------------------------------------------


def test_verbose_json_with_words_and_segments(client, transcriber):
    """Include both requested timestamp granularities in the verbose transcription response.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(
        client,
        {"response_format": "verbose_json", "timestamp_granularities[]": ["word", "segment"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Hello there. General Kenobi."
    assert body["model"] == "groq/whisper-a"
    assert body["duration"] == 2.5
    assert body["language"] == "english"
    assert body["segments"] == [
        {"id": 0, "start": 0.0, "end": 1.2, "text": "Hello there."},
        {"id": 1, "start": 1.3, "end": 2.5, "text": "General Kenobi."},
    ]
    assert body["words"][1] == {"word": "there.", "start": 0.6, "end": 1.2}
    assert r.headers["X-HailIQ-Model"] == "groq/whisper-a"
    assert r.headers["X-HailIQ-Provider"] == "groq"


def test_verbose_json_defaults_to_segments_only(client, transcriber):
    """Include segments by default in the verbose transcription response.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    body = post(client, {"response_format": "verbose_json"}).json()
    assert "segments" in body and "words" not in body


def test_words_only_when_only_words_asked(client, transcriber):
    """Omit segments when the app requests only word timestamps.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    body = post(
        client, {"response_format": "verbose_json", "timestamp_granularities[]": "word"}
    ).json()
    assert "words" in body and "segments" not in body


def test_json_is_just_the_text(client, transcriber):
    """Include only the transcript text in a standard JSON transcription result.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(client)
    assert r.json() == {"text": "Hello there. General Kenobi.", "model": "groq/whisper-a"}


def test_text_format_is_plain_text(client, transcriber):
    """Send raw transcript text with a plain-text Content-Type.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(client, {"response_format": "text"})
    assert r.headers["content-type"].startswith("text/plain")
    assert r.text == "Hello there. General Kenobi."


def test_provider_always_asked_for_verbose_json_with_timestamps(client, transcriber):
    """Request full timestamps upstream even when the caller selects a compact response.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    post(client, {"language": "en", "prompt": "Names: Kenobi", "temperature": "0.2"})
    call = transcriber.calls[0]
    assert call["model"] == "groq/whisper-a"
    assert call["file"] == ("call.wav", AUDIO)
    assert call["response_format"] == "verbose_json"
    assert call["extra_body"] == {"timestamp_granularities": ["segment", "word"]}
    assert call["language"] == "en"
    assert call["prompt"] == "Names: Kenobi"
    assert call["temperature"] == 0.2
    assert call["max_retries"] == 0
    assert call["api_key"] == "gsk-test"


def test_filename_keeps_only_the_base_name(client, transcriber):
    """Remove path components from the client-supplied upload filename.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    post(client, files={"file": ("../../etc/meeting.wav", AUDIO, "audio/wav")})
    assert transcriber.calls[0]["file"][0] == "meeting.wav"


# How real files start, as written by ffmpeg.
WEBM_HEAD = bytes.fromhex("1a45dfa39f4286810142f7810142f2810442f381084282847765626d42878104")
MATROSKA_HEAD = bytes.fromhex("1a45dfa3a34286810142f7810142f2810442f381084282886d6174726f736b61")
MP4_HEAD = b"\x00\x00\x00\x1cftypiso5"


@pytest.mark.parametrize(
    ("name", "head", "expected"),
    [
        ("blob", WEBM_HEAD, "blob.webm"),
        ("rec.weba", WEBM_HEAD, "rec.weba.webm"),
        ("audio.wav", WEBM_HEAD, "audio.wav.webm"),  # the app guessed wrong
        ("rec.WEBM", WEBM_HEAD, "rec.WEBM"),
        ("wav", WEBM_HEAD, "wav.webm"),  # a name, not an extension
        ("blob", MP4_HEAD, "blob.m4a"),
        ("a.mp4", MP4_HEAD, "a.mp4"),
        ("a.mov", b"\x00\x00\x00\x14ftypqt  ", "a.mov"),  # shares MP4's layout, but isn't one
        ("a.3gp", b"\x00\x00\x00\x14ftyp3gp4", "a.3gp"),
        ("a.mka", MATROSKA_HEAD, "a.mka"),  # starts like WebM, but isn't one
        ("blob", b"OggS" + bytes(8), "blob.ogg"),
        ("a.opus", b"OggS" + bytes(8), "a.opus"),
        ("blob", b"fLaC" + bytes(8), "blob.flac"),
        ("blob", b"RIFF\x00\x00\x00\x00WAVE", "blob.wav"),
        ("blob", b"FORM\x00\x00\x00\x00AIFF", "blob.aiff"),
        ("blob", b"ID3" + bytes(9), "blob.mp3"),
        ("blob", b"\xff\xfb" + bytes(10), "blob.mp3"),
        ("blob", b"\xff\xf1" + bytes(10), "blob.aac"),
        ("a.flac", b"ID3" + bytes(9), "a.flac"),  # weak evidence never overrules the app
        ("a.mp3", b"\xff\xf1" + bytes(10), "a.mp3"),
        ("blob", b"RIFF\x00\x00\x00\x00AVI ", "blob"),
        ("blob", b"who knows", "blob"),
        ("a.mp3", b"who knows", "a.mp3"),
        ("blob", b"\xff", "blob"),
    ],
)
def test_name_follows_the_format(name, head, expected):
    """Name an upload by its first bytes when its extension is missing or wrong.

    Args:
        name: Filename the app sent.
        head: Start of the file.
        expected: Name to send to the provider.
    """
    assert transcribe.named_for_format(name, head) == expected


def test_browser_recording_is_sent_whole_under_the_right_name(client, transcriber):
    """Name a browser's "blob" for every provider, and still send it from its first byte.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    sent = WEBM_HEAD + b"the rest"
    assert post(client, files={"file": ("blob", sent, "audio/webm;codecs=opus")}).is_success
    name, content = transcriber.calls[0]["file"]
    assert name == "blob.webm"
    assert (content if isinstance(content, bytes) else content.read()) == sent


def test_clean_fills_duration_from_timestamps_when_missing():
    """Infer transcript duration from timestamps when the provider omits duration."""
    data = transcribe.clean(
        {"text": "hi", "words": [{"word": "hi", "start": 0.0, "end": 0.8}]}, WHISPER
    )
    assert data["duration"] == 0.8
    assert data["segments"] == []


def test_clean_drops_malformed_items():
    """Discard invalid segment and word records while normalizing the provider reply."""
    data = transcribe.clean(
        {
            "text": "x",
            "segments": [{"start": "a", "end": 1, "text": "bad"}, {"start": 0, "end": 1}],
            "words": [{"word": "", "start": 0, "end": 1}, {"word": "ok", "start": -1, "end": 1}],
        },
        WHISPER,
    )
    assert data["segments"] == [{"id": 0, "start": 0.0, "end": 1.0, "text": ""}]
    assert data["words"] == []


# --- the request is checked before anything is sent ----------------------------------------


@pytest.mark.parametrize(
    ("data", "files", "param"),
    [
        ({"model": ""}, None, "model"),
        ({}, {}, "file"),
        ({"response_format": "srt"}, None, "response_format"),
        ({"timestamp_granularities[]": "word"}, None, "timestamp_granularities"),
        ({"response_format": "verbose_json", "timestamp_granularities[]": "char"}, None, None),
        ({"temperature": "2"}, None, "temperature"),
        ({"temperature": "warm"}, None, "temperature"),
        ({"stream": "true"}, None, "stream"),
        ({"mode": "cheap"}, None, "mode"),
        ({}, {"file": ("empty.wav", b"", "audio/wav")}, "file"),
    ],
)
def test_bad_requests_get_400_and_reach_no_provider(client, transcriber, data, files, param):
    """Reject malformed multipart transcription requests before upload dispatch.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        data: Input data to normalize.
        files: Multipart files for the test request.
        param: Field expected in the structured error.
    """
    if files == {}:  # no file at all: send the fields as multipart anyway
        files = {"other": ("x.txt", b"x", "text/plain")}
        data = {**data}
    r = post(client, data, files)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["type"] == "invalid_request_error"
    if param:
        assert r.json()["error"]["param"] in (param, "other")
    assert transcriber.calls == []


def test_chat_alias_is_refused_for_audio(client, transcriber):
    """Reject a chat alias on the transcription endpoint.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(client, {"model": "fast"})
    assert r.status_code == 400
    assert "'fast' is a chat model" in r.json()["error"]["message"]
    assert "whisper" in r.json()["error"]["message"]


def test_transcription_alias_is_refused_for_chat(client, provider):
    """Reject an audio alias on the chat completion endpoint.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = client.post(
        "/v1/chat/completions",
        json={"model": "whisper", "messages": [{"role": "user", "content": "hi"}]},
        headers=auth(),
    )
    assert r.status_code == 400
    assert "'whisper' is a transcription model" in r.json()["error"]["message"]


def test_needs_an_app_key(client, transcriber):
    """Require a valid app credential before reading transcription input.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = client.post(URL, data={"model": "whisper"}, files={"file": ("a.wav", AUDIO)})
    assert r.status_code == 401
    assert transcriber.calls == []


@pytest.fixture
def small_client(settings, registry, ledger, clock):
    """Create a gateway client with a low upload size limit.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.

    Returns:
        An in-process client for transcription limit tests.
    """
    settings.hailiq_max_audio_bytes = 1000
    return TestClient(create_app(settings, registry, CATALOG, ledger, Cooldowns(clock)))


def test_file_over_the_audio_limit_is_413(small_client, transcriber):
    """Return HTTP 413 for a file over the configured upload limit.

    Args:
        small_client: Gateway client configured with a small upload limit.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(small_client, files={"file": ("big.wav", b"x" * 1001, "audio/wav")})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "audio_too_large"
    assert "Compress" in r.json()["error"]["message"]
    assert transcriber.calls == []


def test_body_far_over_the_limit_is_413_before_parsing(small_client, transcriber):
    """Refuse a declared oversized multipart body before parsing it.

    Args:
        small_client: Gateway client configured with a small upload limit.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(small_client, files={"file": ("big.wav", b"x" * 400_000, "audio/wav")})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "audio_too_large"
    assert transcriber.calls == []


def test_audio_limit_is_its_own(client, provider):
    """The 25 MB audio limit applies to the transcription route only; chat keeps 4 MB.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    big = "x" * (5 * 1024 * 1024)
    r = client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": big}]},
        headers=auth(),
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"


# --- routing ---------------------------------------------------------------------------------


def test_rate_limit_falls_back_and_cools_down(client, transcriber):
    """Cool down a rate-limited transcription model and try the next eligible route.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    transcriber.fail("groq/whisper-a", err(litellm.RateLimitError, "groq/whisper-a"))
    r = post(client)
    assert r.status_code == 200
    assert r.json()["model"] == "groq/whisper-b"
    assert r.headers["X-HailIQ-Attempts"] == "2"
    post(client)  # the busy model is skipped now
    assert transcriber.models == ["groq/whisper-a", "groq/whisper-b", "groq/whisper-b"]


def test_bad_request_from_provider_is_returned_not_retried(client, transcriber):
    """Return a transcription provider's input rejection immediately.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    transcriber.fail("groq/whisper-a", err(litellm.BadRequestError, "groq/whisper-a"))
    r = post(client)
    assert r.status_code == 400
    assert transcriber.models == ["groq/whisper-a"]


def test_every_model_failing_is_503(client, transcriber):
    """Return HTTP 503 when every eligible transcription attempt fails.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    for m in ("groq/whisper-a", "groq/whisper-b"):
        transcriber.fail(m, err(litellm.APIConnectionError, m))
    r = post(client)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "all_models_failed"


def test_no_train_never_reaches_a_may_train_model(client, transcriber):
    """Skip transcription routes tagged may-train for a no-train request.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(client, {"model": "open-stt"}, key=SCRIBE_KEY)  # scribeiq defaults to no-train
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "privacy_excluded_all"
    assert transcriber.calls == []


def test_privacy_header_and_field_are_honoured(client, transcriber):
    """Apply transcription privacy options supplied in HTTP headers or multipart fields.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    r = post(client, {"model": "open-stt", "privacy": "no-train"})
    assert r.status_code == 503
    r = post(client, {"model": "open-stt"}, headers={"X-HailIQ-Privacy": "no-train"})
    assert r.status_code == 503
    assert post(client, {"model": "open-stt"}).status_code == 200  # localdeviq: open


def test_missing_provider_key_skips_the_model(client, transcriber, settings):
    """Skip a transcription candidate that has no usable provider credential.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        settings: Isolated gateway settings and temporary data paths.
    """
    settings.keystore.remove("groq")
    r = post(client)
    assert r.status_code == 503
    assert transcriber.calls == []


# --- logging ---------------------------------------------------------------------------------


def test_log_has_metadata_and_audio_seconds_but_no_content(client, transcriber, ledger):
    """Persist audio duration and attempt metadata without file contents or transcript text.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
        ledger: Isolated SQLite ledger used for the test records.
    """
    post(client, files={"file": ("secret-meeting.wav", AUDIO, "audio/wav")})
    assert rows(ledger) == [("transcription", "whisper", "groq/whisper-a", 2.5, "ok", None)]
    dump = "\n".join(sqlite3.connect(ledger.path).iterdump())
    assert "Kenobi" not in dump
    assert "secret-meeting" not in dump


def test_usage_counts_audio_seconds(client, transcriber):
    """Include the total transcribed audio seconds in usage reporting.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    post(client)
    post(client)
    with sqlite3.connect(client.app.state.gateway.ledger.path) as conn:
        total = conn.execute("SELECT SUM(audio_seconds) FROM requests").fetchone()[0]
    assert total == 5.0


def test_models_list_marks_transcription_aliases(client):
    """Mark transcription aliases with their endpoint kind in the model list.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    data = client.get("/v1/models", headers=auth()).json()["data"]
    kinds = {m["id"]: m["kind"] for m in data}
    assert kinds["whisper"] == "transcription"
    assert kinds["fast"] == "chat"


# --- clients and the wire ----------------------------------------------------------------------


def test_openai_sdk_works_unchanged(client, transcriber):
    """Call the transcription endpoint through the official OpenAI client.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    sdk = OpenAI(base_url="http://testserver/v1", api_key=GOOD_KEY, http_client=client)
    result = sdk.audio.transcriptions.create(
        model="whisper",
        file=("call.wav", AUDIO),
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
    )
    assert result.text == "Hello there. General Kenobi."
    assert result.words[0].word == "Hello"
    assert result.segments[1].end == 2.5
    assert result.model_extra["model"] == "groq/whisper-a"


def test_litellm_sends_word_timestamps_to_groq(monkeypatch):
    """Verify that LiteLLM sends Groq timestamp granularities through extra_body.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    seen: dict = {}

    def groq(request: httpx.Request) -> httpx.Response:
        """Capture the SDK's Groq multipart payload and return fixture timestamps.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            The synthetic Groq transcription response.
        """
        seen["url"] = str(request.url)
        seen["fields"] = re.findall(rb'name="([^"]+)"', request.content)
        seen["body"] = request.content
        return httpx.Response(200, json=TRANSCRIPT)

    async def with_mock_client(**kwargs):
        """Invoke the real SDK adapter with a fixture HTTP client.

        Args:
            **kwargs: Transcription options supplied by the gateway.

        Returns:
            The response normalized by the SDK.
        """
        kwargs["client"] = openai.AsyncOpenAI(
            api_key="gsk-test",
            base_url="https://api.groq.com/openai/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(groq)),
        )
        from .conftest import _REAL_ATRANSCRIPTION

        return await _REAL_ATRANSCRIPTION(**kwargs)

    monkeypatch.setattr(litellm, "atranscription", with_mock_client)
    entry = WHISPER.__class__(
        "groq/whisper-large-v3-turbo", "free", "no-train", kind="transcription"
    )
    import asyncio

    response = asyncio.run(
        transcribe.call(entry, transcribe.Audio("a.wav", AUDIO, "json"), caller("gsk-test"))
    )
    assert seen["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert b"timestamp_granularities[]" in seen["fields"]
    assert b"response_format" in seen["fields"]
    assert b"whisper-large-v3-turbo" in seen["body"]
    data = transcribe.clean(response, entry)
    assert data["words"][3] == {"word": "Kenobi.", "start": 2.0, "end": 2.5}
    assert data["duration"] == 2.5


def test_openai_sdk_extra_body_carries_privacy(client, transcriber):
    """Accept a custom privacy field sent through the OpenAI SDK's extra body.

    Args:
        client: In-process HTTP client for the fixture gateway.
        transcriber: Stub transcription provider with an upload history.
    """
    sdk = OpenAI(base_url="http://testserver/v1", api_key=GOOD_KEY, http_client=client)
    with pytest.raises(openai.APIStatusError) as caught:
        sdk.audio.transcriptions.create(
            model="open-stt", file=("call.wav", AUDIO), extra_body={"privacy": "no-train"}
        )
    assert caught.value.status_code == 503
    assert transcriber.calls == []
