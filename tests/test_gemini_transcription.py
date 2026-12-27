"""Gemini Transcribe through /v1/audio/transcriptions: the wire, speakers and the length limit."""

import asyncio
import base64
import json
import sqlite3
from dataclasses import replace

import httpx
import litellm
import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from openai.types.audio import TranscriptionVerbose

from hailiq import providers, transcribe
from hailiq.catalog import CatalogError, ModelEntry, parse_catalog

from .conftest import _REAL_ATRANSCRIPTION, GOOD_KEY, auth, caller, verify_catalog
from .test_elevenlabs import wav

URL = "/v1/audio/transcriptions"
GEMINI = ModelEntry(
    "gemini/gemini-transcribe-1",
    "free",
    "may-train",
    kind="transcription",
    credential="gemini_free",
    transcription_capabilities=frozenset({"diarization"}),
)


def word(text: str, start: str, end: str, speaker: str | None = None) -> dict:
    """Build one word annotation as Gemini documents it.

    Args:
        text: The word.
        start: Start offset, such as `0.100s`.
        end: End offset.
        speaker: Gemini's speaker label, if labels were requested.

    Returns:
        The annotation.
    """
    out = {"type": "word_info", "text": text, "start_offset": start, "end_offset": end}
    out["language_code"] = "en"
    return out | ({"speaker": speaker} if speaker else {})


def reply(words: list[dict]) -> dict:
    """Build a completed Gemini Interactions API response.

    As in Google's own example, the transcript has the punctuation, and the annotations have
    bare words with their UTF-8 byte positions in it.

    Args:
        words: Word annotations whose text is as written in the transcript.

    Returns:
        The response body.
    """
    text, annotations = "", []
    for item in words:
        bare = item["text"].strip(".,!?¿。 ")
        start = len((text + item["text"][: item["text"].index(bare)]).encode())
        annotations.append(
            item | {"text": bare, "start_index": start, "end_index": start + len(bare.encode())}
        )
        text += item["text"] + " "
    content = [{"type": "text", "text": text.strip(), "annotations": annotations}]
    return {"status": "completed", "steps": [{"type": "model_output", "content": content}]}


SPOKEN = [
    word("Hello", "0.100s", "0.400s", "spk:3"),
    word("there.", "0.500s", "1s", "spk:3"),
    word("General", "1.300s", "1.800s", "spk:0"),
    word("Kenobi.", "1.900s", "2.400s", "spk:0"),
]


@pytest.fixture
def gemini(monkeypatch):
    """Run the real LiteLLM adapter against a fake Gemini server.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.

    Returns:
        A dictionary with the `response` to send and the `requests` received.
    """
    state = {"response": httpx.Response(200, json=reply(SPOKEN)), "requests": []}

    def serve(request: httpx.Request) -> httpx.Response:
        """Record the request and answer with the scripted response.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            The scripted response.
        """
        state["requests"].append(request)
        return state["response"]

    monkeypatch.setattr(litellm, "atranscription", _REAL_ATRANSCRIPTION)
    monkeypatch.setattr(
        AsyncHTTPHandler,
        "create_client",
        lambda self, **kwargs: httpx.AsyncClient(
            transport=httpx.MockTransport(serve), follow_redirects=self.follow_redirects
        ),
    )
    return state


def run(audio: transcribe.Audio) -> dict:
    """Send one file through the Gemini adapter and normalize the reply.

    Args:
        audio: The upload and its options.

    Returns:
        HailIQ's shared transcription fields.
    """
    return transcribe.clean(
        asyncio.run(transcribe.call(GEMINI, audio, caller("test-key"))), GEMINI, audio
    )


def test_request_has_word_timestamps_and_no_speakers_unless_asked(gemini):
    """Leave speaker labels out by default: Gemini refuses them on long recordings.

    Args:
        gemini: Fake Gemini server.
    """
    data = run(transcribe.Audio("talk.m4a", wav(3), options={"language": "en"}))
    [request] = gemini["requests"]
    assert request.url.path == "/v1beta/interactions"
    body = json.loads(request.content)
    assert body["model"] == "gemini-transcribe-1"
    assert body["input"][0]["mime_type"] == "audio/m4a"
    assert base64.b64decode(body["input"][0]["data"]) == wav(3)  # not LiteLLM's placeholder
    assert body["store"] is False
    config = body["generation_config"]["transcription_config"]
    assert config["mode"] == {"type": "verbatim", "timestamp_granularities": ["word"]}
    assert config["language_codes"] == ["en-US"]
    assert data["words"][0] == {"word": "Hello", "start": 0.1, "end": 0.4}
    assert data["words"][1]["word"] == "there."  # punctuation included, like other providers
    assert set(data["words"][0]) == {"word", "start", "end"}
    assert data["segments"][0]["text"] == data["text"] == "Hello there. General Kenobi."
    assert "speaker" not in data["segments"][0]
    assert data["language"] == "en"
    assert data["duration"] == 3.0  # the file's length, not the end of the last word


def test_diarize_names_speakers_like_elevenlabs(gemini):
    """Ask for labels and rename them in speaking order, on every call.

    Args:
        gemini: Fake Gemini server.
    """
    run(transcribe.Audio("a.wav", wav(3)))  # must not switch labels off for the next request
    data = run(transcribe.Audio("a.wav", wav(3), diarize=True))
    config = json.loads(gemini["requests"][1].content)["generation_config"]["transcription_config"]
    assert config["mode"]["diarization_mode"] == "speaker"
    assert [w["speaker"] for w in data["words"]] == ["speaker_0"] * 2 + ["speaker_1"] * 2
    assert [(s["speaker"], s["text"]) for s in data["segments"]] == [
        ("speaker_0", "Hello there."),
        ("speaker_1", "General Kenobi."),
    ]


def test_segments_keep_the_transcript_as_written(gemini):
    """Cut segments by byte position, so accents and text without spaces survive.

    Args:
        gemini: Fake Gemini server.
    """
    body = reply([word("¿Qué", "0s", "1s", "a"), word("tal?", "1s", "2s", "a")])
    [content] = body["steps"][0]["content"]
    spaceless = {
        "text": "你好。",
        "annotations": [
            word("你", "3s", "3.2s", "b") | {"start_index": 0, "end_index": 3},
            word("好", "3.2s", "3.4s", "b") | {"start_index": 3, "end_index": 6},
        ],
    }
    body["steps"][0]["content"] = [content, {"type": "text"} | spaceless]
    gemini["response"] = httpx.Response(200, json=body)
    data = run(transcribe.Audio("a.wav", wav(4), diarize=True))
    assert [s["text"] for s in data["segments"]] == ["¿Qué tal?", "你好。"]
    assert data["text"] == "¿Qué tal? 你好。"


def test_opening_punctuation_goes_with_the_next_speaker(gemini):
    """Keep `¿` with the question it opens when the speaker changes there.

    Args:
        gemini: Fake Gemini server.
    """
    turns = [word("Right.", "0s", "1s", "a"), word("¿Qué", "1s", "2s", "b")]
    gemini["response"] = httpx.Response(200, json=reply([*turns, word("tal?", "2s", "3s", "b")]))
    data = run(transcribe.Audio("a.wav", wav(3), diarize=True))
    assert [s["text"] for s in data["segments"]] == ["Right.", "¿Qué tal?"]
    assert [w["word"] for w in data["words"]] == ["Right.", "¿Qué", "tal?"]


@pytest.mark.parametrize(
    ("gap", "opening"),
    [("", ""), (" ", ""), (". ", ""), (". ¿", "¿"), (' "', '"'), (" - ", ""), ("。「", "「")],
)
def test_gap_between_words_is_shared_out(gap, opening):
    """Split what is between two words into closing and opening punctuation.

    Args:
        gap: Text between the words.
        opening: The part that belongs to the second word.
    """
    assert transcribe._opening(gap) == opening


def test_words_without_positions_still_make_segments(gemini):
    """Fall back to the bare words when Gemini doesn't say where they are.

    Args:
        gemini: Fake Gemini server.
    """
    content = [{"type": "text", "text": "Hello there.", "annotations": SPOKEN[:2]}]
    gemini["response"] = httpx.Response(
        200, json={"status": "completed", "steps": [{"content": content}]}
    )
    data = run(transcribe.Audio("a.wav", wav(3)))
    assert [s["text"] for s in data["segments"]] == ["Hello there."]


def test_redirects_are_not_followed(gemini):
    """Keep the key and the audio from any other host.

    Args:
        gemini: Fake Gemini server.
    """
    gemini["response"] = httpx.Response(307, headers={"location": "https://elsewhere.example/"})
    with pytest.raises(Exception):  # noqa: B017 - whichever error LiteLLM makes of it
        run(transcribe.Audio("a.wav", wav(1)))
    assert [r.url.host for r in gemini["requests"]] == ["generativelanguage.googleapis.com"]


def test_bad_words_are_dropped_without_shifting_speakers(gemini):
    """Skip a word without times and mark a word without a label as unknown.

    Args:
        gemini: Fake Gemini server.
    """
    broken = {"type": "word_info", "text": "um", "speaker": "spk:9"}
    words = [broken, SPOKEN[0], word("yes", "2s", "2.5s")]
    gemini["response"] = httpx.Response(200, json=reply(words))
    data = run(transcribe.Audio("a.wav", wav(3), diarize=True))
    assert [(w["word"], w["speaker"]) for w in data["words"]] == [
        ("Hello", "speaker_0"),
        ("yes", "unknown"),
    ]


def test_silence_and_unreadable_length_still_answer(gemini):
    """Return an empty transcript for silence, even when the length can't be read.

    Args:
        gemini: Fake Gemini server.
    """
    gemini["response"] = httpx.Response(200, json={"status": "completed", "steps": []})
    data = run(transcribe.Audio("a.wav", b"not really audio"))
    assert data["language"] == "unknown"  # a string, as the OpenAI SDK requires
    assert (data["text"], data["words"], data["segments"], data["duration"]) == ("", [], [], None)


def test_unknown_length_is_a_number_for_the_sdk(gemini_alias, gemini, ledger):
    """Answer silence of unknown length in the SDK's shape, and log the length as unknown.

    Args:
        gemini_alias: Client with a Gemini alias.
        gemini: Fake Gemini server.
        ledger: Isolated SQLite ledger used for the test records.
    """
    gemini["response"] = httpx.Response(200, json={"status": "completed", "steps": []})
    response = gemini_alias.post(
        URL,
        headers=auth(GOOD_KEY),
        data={
            "model": "gemini-transcribe",
            "privacy": "open",
            "response_format": "verbose_json",
        },
        files={"file": ("a.webm", b"unreadable", "audio/webm")},
    )
    assert response.status_code == 200, response.text
    assert TranscriptionVerbose.model_validate(response.json(), strict=True).duration == 0
    with sqlite3.connect(ledger.path) as conn:
        assert conn.execute("SELECT audio_seconds FROM requests").fetchall() == [(None,)]


@pytest.mark.parametrize("name", ["blob", "recording.weba", "audio.wav"])
def test_browser_recording_is_labelled_webm(gemini_alias, gemini, name):
    """Tell Gemini a browser recording is WebM, not WAV, whatever the app called it.

    Args:
        gemini_alias: Client with a Gemini alias.
        gemini: Fake Gemini server.
        name: Filename the app sent.
    """
    content = b"\x1aE\xdf\xa3\x9fB\x82\x84webm and the rest of a recording"
    response = gemini_alias.post(
        URL,
        headers=auth(GOOD_KEY),
        data={"model": "gemini-transcribe", "privacy": "open"},
        files={"file": (name, content, "audio/webm;codecs=opus")},
    )
    assert response.status_code == 200, response.text
    [part] = json.loads(gemini["requests"][0].content)["input"]
    assert part["mime_type"] == "audio/webm"
    assert base64.b64decode(part["data"]) == content


def test_duration_reaches_the_last_word(gemini):
    """Correct a length estimated too short.

    Args:
        gemini: Fake Gemini server.
    """
    audio = transcribe.Audio("a.mp3", b"mp3")
    audio._seconds = 1.0
    assert run(audio)["duration"] == 2.4


def test_chinese_sentences_split_long_segments():
    """End a segment over 30 seconds at a Chinese or Japanese full stop."""
    words = [
        {"word": "你好。", "start": 0.0, "end": 31.0},
        {"word": "再见。", "start": 31.0, "end": 33.0},
    ]
    assert [s["text"] for s in transcribe.group_segments(words)] == ["你好。", "再见。"]


@pytest.mark.parametrize(
    ("status", "outcome", "retryable"),
    [(429, "rate_limited", True), (503, "provider_error", True), (400, "bad_request", False)],
)
def test_errors_are_classified(gemini, status, outcome, retryable):
    """Fall back on Gemini's rate limits and outages, but not on a bad request.

    Args:
        gemini: Fake Gemini server.
        status: HTTP status Gemini answers with.
        outcome: Expected gateway outcome.
        retryable: Whether another model may be tried.
    """
    gemini["response"] = httpx.Response(status, json={"error": {"message": "no"}})
    with pytest.raises(Exception) as caught:
        run(transcribe.Audio("a.wav", wav(1)))
    failure = providers.classify(caught.value, GEMINI)
    assert (failure.outcome, failure.retryable) == (outcome, retryable)


@pytest.fixture
def gemini_alias(client, settings):
    """Add an approved Gemini transcription alias to the test gateway.

    Args:
        client: In-process HTTP client for the fixture gateway.
        settings: Isolated settings whose key store holds the billing approvals.

    Returns:
        The same client.
    """
    gateway = client.app.state.gateway
    [profile] = [n for n, p in gateway.catalog.credentials.items() if p.provider == "gemini"]
    entry = replace(GEMINI, credential=profile)
    gateway.catalog = replace(
        gateway.catalog,
        transcription={**gateway.catalog.transcription, "gemini-transcribe": (entry,)},
    )
    verify_catalog(settings, gateway.catalog)
    return client


def post(client, seconds: float, **data):
    """Upload a silent file to the Gemini alias.

    Args:
        client: In-process HTTP client for the fixture gateway.
        seconds: Length of the file.
        **data: Extra form fields.

    Returns:
        The HTTP response.
    """
    return client.post(
        URL,
        headers=auth(GOOD_KEY),
        data={"model": "gemini-transcribe", "privacy": "open", **data},
        files={"file": ("a.wav", wav(seconds, rate=100), "audio/wav")},
    )


def test_upload_through_the_endpoint(gemini_alias, gemini, ledger):
    """Answer a real multipart upload with labelled words and log only metadata.

    Args:
        gemini_alias: Client with a Gemini alias.
        gemini: Fake Gemini server.
        ledger: Isolated SQLite ledger used for the test records.
    """
    response = post(
        gemini_alias,
        5,
        diarize="true",
        response_format="verbose_json",
        **{"timestamp_granularities[]": ["word", "segment"]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # The OpenAI SDK's strict shape. Segments are left out: HailIQ's shared format has never had
    # Whisper's per-segment statistics, whichever provider answered.
    TranscriptionVerbose.model_validate({k: v for k, v in body.items() if k != "segments"})
    assert (body["model"], body["language"], body["duration"]) == (GEMINI.model, "en", 5.0)
    assert body["words"][2]["speaker"] == "speaker_1"
    assert [s["text"] for s in body["segments"]] == ["Hello there.", "General Kenobi."]
    assert len(gemini["requests"]) == 1
    with sqlite3.connect(ledger.path) as conn:
        logged = conn.execute("SELECT model_used, audio_seconds, status FROM requests").fetchall()
        everything = "\n".join(conn.iterdump())
    assert logged == [(GEMINI.model, 5.0, "ok")]
    assert not any(text in everything for text in ("Hello", "there", "General", "Kenobi"))


def test_speakers_on_a_long_file_are_refused_before_upload(gemini_alias, transcriber):
    """Return a clear 400 for speaker labels on a recording over 15 minutes.

    Args:
        gemini_alias: Client with a Gemini alias.
        transcriber: Spy standing in for transcription providers.
    """
    response = post(gemini_alias, 901, diarize="true")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "audio_too_long_for_speakers"
    assert transcriber.calls == []


def test_speakers_need_a_readable_length(gemini_alias, transcriber):
    """Refuse labels when the 15-minute limit can't be checked, but accept the file without them.

    Args:
        gemini_alias: Client with a Gemini alias.
        transcriber: Spy standing in for transcription providers.
    """
    form = {"model": "gemini-transcribe", "privacy": "open"}
    files = {"file": ("a.webm", b"not a length HailIQ can read", "audio/webm")}
    refused = gemini_alias.post(
        URL, headers=auth(GOOD_KEY), data=form | {"diarize": "true"}, files=files
    )
    assert refused.status_code == 400
    assert refused.json()["error"]["code"] == "audio_unreadable"
    assert transcriber.calls == []
    assert gemini_alias.post(URL, headers=auth(GOOD_KEY), data=form, files=files).is_success


def test_unsupported_options_are_refused(gemini_alias, transcriber):
    """Refuse options Gemini can't honor rather than ignore them.

    Args:
        gemini_alias: Client with a Gemini alias.
        transcriber: Spy standing in for transcription providers.
    """
    for extra in (
        {"diarize": "true", "num_speakers": "2"},
        {"prompt": "names"},
        {"temperature": "0.8"},
    ):
        response = post(gemini_alias, 5, **extra)
        assert response.json()["error"]["code"] == "audio_options_unavailable"
    assert transcriber.calls == []
    assert post(gemini_alias, 5, temperature="0").is_success  # 0 asks for nothing special


def test_no_train_never_reaches_gemini(gemini_alias, transcriber):
    """Keep no-train audio away from Gemini's free tier.

    Args:
        gemini_alias: Client with a Gemini alias.
        transcriber: Spy standing in for transcription providers.
    """
    response = post(gemini_alias, 5, privacy="no-train")
    assert response.json()["error"]["code"] == "privacy_excluded_all"
    assert transcriber.calls == []


def test_length_limit_only_applies_to_speaker_labels():
    """Accept long files without labels, and labels up to the limit."""
    long, short = wav(901, rate=100), wav(900, rate=100)
    eleven = replace(GEMINI, model="elevenlabs/scribe_v3")
    assert transcribe.refusal(GEMINI, transcribe.Audio("a.wav", long)) is None
    assert transcribe.refusal(GEMINI, transcribe.Audio("a.wav", short, diarize=True)) is None
    assert transcribe.refusal(GEMINI, transcribe.Audio("a.wav", long, diarize=True)) is not None
    assert transcribe.refusal(eleven, transcribe.Audio("a.wav", long, diarize=True)) is None


def test_files_over_an_hour_are_refused():
    """Refuse a recording too long for one plain request, unless its length is a guess."""
    hours = wav(3601, rate=10)
    code, _ = transcribe.refusal(GEMINI, transcribe.Audio("a.wav", hours))
    assert code == "audio_too_long"
    assert transcribe.refusal(GEMINI, transcribe.Audio("a.wav", wav(3600, rate=10))) is None
    guessed = transcribe.Audio("a.mp3", b"\xff\xfb\x90\x00" + b"\x00" * 400, diarize=True)
    guessed._seconds = 9999.0
    assert transcribe.refusal(GEMINI, guessed) is None


@pytest.mark.parametrize("tag", [b"", b"ID3\x04\x00\x00\x00\x00\x40\x00" + b"\x00" * 8192])
def test_mp3_length_is_exact_only_with_a_length_header(tag):
    """Look for the header in the first frame, past an ID3 tag of any size.

    Args:
        tag: Bytes before the first frame.
    """
    frame = b"\xff\xfb\x90\x00" + b"\x00" * 32
    assert transcribe.Audio("a.mp3", tag + frame + b"Xing" + b"\x00" * 400).length_is_exact()
    assert not transcribe.Audio("a.wav", tag + frame + b"\x00" * 400).length_is_exact()
    assert transcribe.Audio("a.mp3", wav(1)).length_is_exact()


def test_catalog_accepts_only_what_gemini_supports():
    """Allow the diarization capability for Gemini and refuse the others."""

    def catalog(caps):
        """Parse a catalog with one Gemini transcription model.

        Args:
            caps: Capabilities to declare.

        Returns:
            The parsed catalog.
        """
        entry = {"model": GEMINI.model, "tier": "free", "capabilities": caps}
        return parse_catalog(
            {
                "providers": {"gemini": {"data": "may-train"}},
                "aliases": {"fast": [{"model": "groq/a", "tier": "free", "data": "no-train"}]},
                "transcription": {"gemini-transcribe": [entry]},
            }
        )

    [entry] = catalog(["diarization"]).transcription["gemini-transcribe"]
    assert (entry.data, entry.transcription_capabilities) == ("may-train", {"diarization"})
    for caps in (["prompt"], ["diarization", "num_speakers"]):
        with pytest.raises(CatalogError, match="invalid transcription capabilities"):
            catalog(caps)
