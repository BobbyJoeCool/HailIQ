"""Speech, images and paid transcription: what each provider is sent, and what an app gets back.

Every provider is an httpx.MockTransport; the requests checked here follow their documentation.
"""

import asyncio
import base64
import io
import json
import logging
import sqlite3
import struct
import wave
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import httpx
import litellm
import pytest
import yaml
from fastapi.testclient import TestClient
from openai import OpenAI

from hailiq import check, images, media, providers, speech, transcribe
from hailiq.catalog import (
    KIND_PROVIDERS,
    Catalog,
    CatalogError,
    CredentialProfile,
    ModelEntry,
    parse_catalog,
)
from hailiq.cooldown import Cooldowns
from hailiq.main import create_app

from .conftest import (
    _REAL_ACOMPLETION,
    _REAL_ATRANSCRIPTION,
    GOOD_KEY,
    GROQ,
    SCRIBE_KEY,
    auth,
    caller,
    verify_catalog,
)
from .test_catalog import EXAMPLE_MODELS
from .test_elevenlabs import wav

ACCOUNT = "0123456789abcdef0123456789abcdef"
TEXT = "Read me <aloud> & well."
AUDIO = b"\xff\xfbfake-mp3"
PNG = b"\x89PNG\r\n\x1a\nfake"
JPEG = b"\xff\xd8\xfffake"


def png(width, height):
    """Build the start of a PNG, which is all HailIQ reads.

    Args:
        width: Width in pixels.
        height: Height in pixels.

    Returns:
        The signature and the header.
    """
    sides = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + sides + b"rest"


def voice(provider, model, name, tier="paid", data="no-train", **extra):
    """Build a speech entry with one voice called `guide`.

    Args:
        provider: Provider prefix.
        model: Provider's model name.
        name: Provider's voice name.
        tier: Billing tier.
        data: Data policy.
        **extra: Other ModelEntry fields.

    Returns:
        The catalog entry, at $10 per million characters when paid.
    """
    price = 10.0 if tier == "paid" else None
    fields = {"kind": "speech", "unit_price": price, "voices": (("guide", name),)} | extra
    return ModelEntry(f"{provider}/{model}", tier, data, **fields)


VENICE = voice("venice", "tts-a", "af_sky")
DEEPINFRA = voice("deepinfra", "vendor/tts-b", "af_bella")
DEEPGRAM = voice("deepgram", "aura-x", "thalia-en")
AZURE = voice("azure", "neural", "en-US-AvaNeural", "free", "may-train", credential="azure_free")
SPEECHIFY = voice("speechify", "simba-x", "harper_32")
CLOUDFLARE = voice("cloudflare", "@cf/vendor/aura-x", "thalia")


def picture(provider, model, **extra):
    """Build a paid image entry at 2 cents an image.

    Args:
        provider: Provider prefix.
        model: Provider's model name.
        **extra: Other ModelEntry fields.

    Returns:
        The catalog entry.
    """
    return ModelEntry(
        f"{provider}/{model}", "paid", "no-train", kind="image", unit_price=0.02, **extra
    )


VENICE_IMAGE = picture("venice", "paint-a")
DEEPINFRA_IMAGE = picture("deepinfra", "vendor/paint-b")
CLOUDFLARE_IMAGE = picture("cloudflare", "@cf/vendor/paint-c")
VENICE_EDIT = replace(picture("venice", "edit-a"), kind="edit")
CLOUDFLARE_EDIT = ModelEntry(
    "cloudflare/@cf/vendor/edit-b", "free", "no-train", kind="edit", credential="cloudflare_free"
)

NOVA = ModelEntry(
    "deepgram/nova-x",
    "paid",
    "no-train",
    kind="transcription",
    transcription_capabilities=frozenset({"diarization"}),
    unit_price=0.06,
)
CF_WHISPER = ModelEntry(
    "cloudflare/@cf/vendor/whisper-x",
    "paid",
    "no-train",
    kind="transcription",
    transcription_capabilities=frozenset({"prompt"}),
    unit_price=0.06,
)
DI_WHISPER = replace(CF_WHISPER, model="deepinfra/vendor/whisper-y")

MEDIA_CATALOG = Catalog(
    credentials={"azure_free": CredentialProfile("azure", "azure", True)},
    aliases={"fast": (GROQ,)},
    transcription={"nova": (NOVA,), "edge": (CF_WHISPER,), "deep": (DI_WHISPER,)},
    speech={
        "voice": (VENICE, DEEPINFRA),
        "azure-first": (AZURE, VENICE),
        "deepgram-first": (DEEPGRAM, VENICE),
        "speechify": (SPEECHIFY,),
        "azure": (AZURE,),
    },
    image={"picture": (VENICE_IMAGE, DEEPINFRA_IMAGE), "edge-picture": (CLOUDFLARE_IMAGE,)},
    edit={"repaint": (VENICE_EDIT,)},
    monthly_paid_cap_usd=1.0,
    request_timeout_seconds=5,
)
# Its Cloudflare key is a free one, which paid Cloudflare models may not use: hence its own catalog.
FREE_EDITS = replace(
    MEDIA_CATALOG,
    credentials={"cloudflare_free": CredentialProfile("cloudflare", "cloudflare", True)},
    speech={},
    image={},
    edit={"edge-repaint": (CLOUDFLARE_EDIT,), "either": (CLOUDFLARE_EDIT, VENICE_EDIT)},
)


class Web:
    """A fake internet: answers by host and keeps every request."""

    def __init__(self):
        """Start with no answers, so an unexpected host fails the test."""
        self.calls: list[httpx.Request] = []
        self.answers: dict = {}

    def __call__(self, request):
        """Record a request and give its host's answer.

        Args:
            request: Outgoing HTTP request.

        Returns:
            The scripted response.

        Raises:
            Exception: The scripted failure.
        """
        request.read()
        self.calls.append(request)
        answer = self.answers[request.url.host]
        if isinstance(answer, Exception):
            raise answer
        # A fresh response each time: httpx consumes the body.
        return httpx.Response(
            answer.status_code, headers=answer.headers, content=answer.content, request=request
        )

    def client(self):
        """Make a client that can only reach this fake internet.

        Returns:
            An HTTP client.
        """
        return httpx.AsyncClient(transport=httpx.MockTransport(self), follow_redirects=False)


def sound(content=AUDIO, kind="audio/mpeg"):
    """Build a provider's audio reply.

    Args:
        content: Audio bytes.
        kind: Media type.

    Returns:
        The response.
    """
    return httpx.Response(200, content=content, headers={"content-type": kind})


@pytest.fixture
def web():
    """Provide a fake internet.

    Returns:
        The request recorder.
    """
    return Web()


@pytest.fixture
def api(settings, registry, ledger, clock, web):
    """Create a gateway with every new provider's key set, on the fake internet.

    Args:
        settings: Isolated gateway settings.
        registry: App registry; `scribeiq` may use paid models.
        ledger: Isolated request log.
        clock: Controllable clock for cooldowns.
        web: Fake internet.

    Returns:
        An in-process API client.
    """
    store = settings.attach_keystore()
    store.set("azure", "azure-test-key-1234", "eastus")
    store.set("cloudflare", "cloudflare-test-key-1234", ACCOUNT)
    for name in ("deepgram", "deepinfra", "speechify", "venice"):
        store.set(name, f"{name}-test-key-1234")
    verify_catalog(settings, MEDIA_CATALOG)
    app = create_app(settings, registry, MEDIA_CATALOG, ledger, Cooldowns(clock))
    app.state.gateway.http = web.client
    return TestClient(app)


@pytest.fixture
def free_api(api, settings, registry, ledger, clock, web):
    """Create a gateway whose Cloudflare key may only be used for free edits.

    Args:
        api: Gateway whose setup stored the keys.
        settings: Isolated gateway settings.
        registry: App registry.
        ledger: Isolated request log.
        clock: Controllable clock for cooldowns.
        web: Fake internet.

    Returns:
        An in-process API client.
    """
    verify_catalog(settings, FREE_EDITS)
    app = create_app(settings, registry, FREE_EDITS, ledger, Cooldowns(clock))
    app.state.gateway.http = web.client
    return TestClient(app)


def say(api, alias="voice", key=SCRIBE_KEY, **fields):
    """Ask for speech.

    Args:
        api: API client.
        alias: Speech alias.
        key: App key.
        **fields: Fields to add or replace.

    Returns:
        The HTTP response.
    """
    body = {"model": alias, "input": TEXT, "voice": "guide"} | fields
    return api.post("/v1/audio/speech", json=body, headers=auth(key))


def draw(api, alias="picture", key=SCRIBE_KEY, **fields):
    """Ask for an image.

    Args:
        api: API client.
        alias: Image alias.
        key: App key.
        **fields: Fields to add or replace.

    Returns:
        The HTTP response.
    """
    body = {"model": alias, "prompt": "a red kite"} | fields
    return api.post("/v1/images/generations", json=body, headers=auth(key))


def listen(api, alias, content=None, **fields):
    """Upload a recording.

    Args:
        api: API client.
        alias: Transcription alias.
        content: File to send, or None for a 60-second WAV.
        **fields: Form fields to add.

    Returns:
        The HTTP response.
    """
    return api.post(
        "/v1/audio/transcriptions",
        data={"model": alias, "response_format": "verbose_json"} | fields,
        files={"file": ("a.wav", wav(60) if content is None else content, "audio/wav")},
        headers=auth(SCRIBE_KEY),
    )


def logged(settings):
    """Read the newest request row.

    Args:
        settings: Settings naming the database.

    Returns:
        The row's endpoint, status, model, cost and error.
    """
    with closing(sqlite3.connect(settings.hailiq_db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM requests ORDER BY id DESC LIMIT 1").fetchone()
    return {k: row[k] for k in ("endpoint", "status", "model_used", "cost_usd", "error")}


# --- speech: what each provider is sent ---------------------------------------------------


def spoken_request(web, entry, answer, **fields):
    """Have one provider read a text, and return what it was sent.

    Args:
        web: Fake internet.
        entry: Speech model to call.
        answer: The provider's reply.
        **fields: Speech options to replace.

    Returns:
        The request and the audio HailIQ took from the reply.
    """
    hosts = {
        "venice": "api.venice.ai",
        "deepinfra": "api.deepinfra.com",
        "deepgram": "api.deepgram.com",
        "azure": "eastus.tts.speech.microsoft.com",
        "speechify": "api.speechify.ai",
        "cloudflare": "api.cloudflare.com",
    }
    web.answers[hosts[entry.provider]] = answer
    detail = {"azure": "eastus", "cloudflare": ACCOUNT}.get(entry.provider)
    item = replace(speech.Speech(TEXT, "guide"), **fields)
    spoken = asyncio.run(speech.call(entry, item, caller("test-key", detail, web.client)))
    return web.calls[-1], spoken


@pytest.mark.parametrize(
    ("entry", "url", "model", "name"),
    [
        (VENICE, "https://api.venice.ai/api/v1/audio/speech", "tts-a", "af_sky"),
        (
            DEEPINFRA,
            "https://api.deepinfra.com/v1/openai/audio/speech",
            "vendor/tts-b",
            "af_bella",
        ),
    ],
)
def test_openai_style_speech(web, entry, url, model, name):
    """Send Venice and DeepInfra OpenAI's own request, with their voice name.

    Args:
        web: Fake internet.
        entry: Speech model.
        url: Endpoint it should reach.
        model: Model name the provider should see.
        name: Voice name the provider should see.
    """
    request, spoken = spoken_request(web, entry, sound(), format="wav", speed=1.5)
    assert str(request.url) == url and spoken.content == AUDIO
    assert request.headers["authorization"] == "Bearer test-key"
    assert json.loads(request.content) == {
        "model": model,
        "input": TEXT,
        "voice": name,
        "response_format": "wav",
        "speed": 1.5,
    }


@pytest.mark.parametrize(
    ("fmt", "options"),
    [
        ("mp3", {"encoding": "mp3"}),
        ("opus", {"encoding": "opus", "container": "ogg"}),
        ("wav", {"encoding": "linear16", "container": "wav", "sample_rate": "24000"}),
        ("pcm", {"encoding": "linear16", "container": "none", "sample_rate": "24000"}),
    ],
)
def test_deepgram_speech(web, fmt, options):
    """Put Deepgram's voice in the model name, and opt out of its training program.

    Args:
        web: Fake internet.
        fmt: Audio format the app asked for.
        options: Deepgram's settings for it.
    """
    request, _ = spoken_request(web, DEEPGRAM, sound(), format=fmt)
    assert request.url.path == "/v1/speak"
    assert dict(request.url.params) == {
        "model": "aura-x-thalia-en",
        "mip_opt_out": "true",
        **options,
    }
    assert request.headers["authorization"] == "Token test-key"
    assert json.loads(request.content) == {"text": TEXT}


def test_cloudflare_speech(web):
    """Run Cloudflare's model under the key's account.

    Args:
        web: Fake internet.
    """
    request, _ = spoken_request(web, CLOUDFLARE, sound(), format="wav")
    assert request.url.path == f"/client/v4/accounts/{ACCOUNT}/ai/run/@cf/vendor/aura-x"
    assert json.loads(request.content) == {
        "text": TEXT,
        "speaker": "thalia",
        "encoding": "linear16",
        "container": "wav",
        "sample_rate": 24000,
    }


def test_azure_speech_escapes_the_text(web):
    """Send Azure valid markup in which the app's text can't add tags of its own.

    Args:
        web: Fake internet.
    """
    request, _ = spoken_request(web, AZURE, sound(), text=TEXT + "\x07", speed=1.25)
    assert str(request.url) == "https://eastus.tts.speech.microsoft.com/cognitiveservices/v1"
    assert request.headers["ocp-apim-subscription-key"] == "test-key"
    assert request.headers["x-microsoft-outputformat"] == "audio-24khz-96kbitrate-mono-mp3"
    assert request.headers["content-type"] == "application/ssml+xml"
    assert "authorization" not in request.headers
    root = ET.fromstring(request.content)  # noqa: S314 - HailIQ wrote it
    ns = "{http://www.w3.org/2001/10/synthesis}"
    (spoken_voice,) = root
    (prosody,) = spoken_voice
    assert spoken_voice.get("name") == "en-US-AvaNeural"
    assert root.get("{http://www.w3.org/XML/1998/namespace}lang") == "en-US"
    assert prosody.tag == f"{ns}prosody" and prosody.get("rate") == "1.25"
    assert prosody.text == TEXT and len(prosody) == 0


def test_speechify_speech(web):
    """Decode Speechify's audio from JSON, and keep text that looks like markup literal.

    Args:
        web: Fake internet.
    """
    data = {"audio_data": base64.b64encode(AUDIO).decode(), "billable_characters_count": 7}
    request, spoken = spoken_request(web, SPEECHIFY, httpx.Response(200, json=data), text="<b> hi")
    assert request.url.path == "/v1/audio/speech"
    assert json.loads(request.content) == {
        "input": "<speak>&lt;b&gt; hi</speak>",
        "voice_id": "harper_32",
        "model": "simba-x",
        "output_format": "mp3_24000_128",
    }
    assert spoken == speech.Spoken(AUDIO, 7)


def wav_file(samples, riff=None, data=None, extra=b""):
    """Build a 24 kHz mono WAV file, whose header may lie about its length.

    Args:
        samples: Audio bytes.
        riff: Size to claim for the whole file, or None for the real one.
        data: Size to claim for the audio, or None for the real one.
        extra: Whole chunks to put before the audio.

    Returns:
        The file.
    """
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
    audio = b"data" + struct.pack("<I", len(samples) if data is None else data) + samples
    body = b"WAVE" + fmt + extra + audio
    return b"RIFF" + struct.pack("<I", len(body) if riff is None else riff) + body


# A chunk with an odd size, so it is followed by a byte of padding.
NOTE = b"LIST" + struct.pack("<I", 5) + b"INFOx\0"
SAMPLES = b"\x01\x02" * 2400


@pytest.mark.parametrize("extra", [b"", NOTE])
@pytest.mark.parametrize(
    ("riff", "data"),
    [
        (0xFFFFFFFF, 0xFFFFFFFF),  # as Speechify sends it
        (0x7FFF0024, 0x7FFF0000),  # as Cloudflare sends it
        (None, None),  # already right, so nothing changes
    ],
)
def test_wav_header_gets_the_real_length(web, riff, data, extra):
    """Replace a provider's placeholder lengths, leaving the audio as it was.

    Args:
        web: Fake internet.
        riff: Size the provider claims for the file.
        data: Size the provider claims for the audio.
        extra: Chunks before the audio.
    """
    sent = wav_file(SAMPLES, riff, data, extra)
    reply = httpx.Response(200, json={"audio_data": base64.b64encode(sent).decode()})
    _, spoken = spoken_request(web, SPEECHIFY, reply, format="wav")
    assert spoken.content == wav_file(SAMPLES, extra=extra)
    with wave.open(io.BytesIO(spoken.content)) as file:
        assert file.getnframes() == 2400 and file.readframes(9999) == SAMPLES


def test_wav_that_was_cut_short_still_says_so(web):
    """Leave a believable length alone, so an app can tell that audio is missing.

    Args:
        web: Fake internet.
    """
    cut = wav_file(SAMPLES)[:-1000]
    reply = httpx.Response(200, json={"audio_data": base64.b64encode(cut).decode()})
    _, spoken = spoken_request(web, SPEECHIFY, reply, format="wav")
    assert spoken.content == cut


def test_wav_length_through_the_endpoint(api, web):
    """Send an app a WAV with its real length when the provider left a placeholder.

    Args:
        api: API client.
        web: Fake internet.
    """
    web.answers["api.venice.ai"] = sound(wav_file(SAMPLES, 0xFFFFFFFF, 0xFFFFFFFF), "audio/wav")
    r = say(api, response_format="wav")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(r.content)) as file:
        assert file.getnframes() == 2400


@pytest.mark.parametrize("content", [AUDIO, b"RIFF", b"RIFF\0\0\0\0WAVE", wav_file(b"")[:30]])
def test_odd_wav_replies_do_not_crash(web, content):
    """Pass on bytes that aren't a whole WAV file without failing.

    Args:
        web: Fake internet.
        content: What the provider sent.
    """
    reply = httpx.Response(200, json={"audio_data": base64.b64encode(content).decode()})
    _, spoken = spoken_request(web, SPEECHIFY, reply, format="wav")
    assert spoken.content == content


# --- speech: the endpoint -----------------------------------------------------------------


def test_speech_reply_cost_and_log(api, web, settings, caplog):
    """Return the audio with its type, and log the cost but never the text.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    web.answers["api.venice.ai"] = sound()
    r = say(api)
    assert r.status_code == 200 and r.content == AUDIO
    assert r.headers["content-type"] == "audio/mpeg"
    assert r.headers["x-hailiq-model"] == VENICE.model
    row = logged(settings)
    assert row["endpoint"] == "speech" and row["status"] == "ok"
    assert row["cost_usd"] == pytest.approx(len(TEXT) * 10 / 1e6)
    assert "Read me" not in caplog.text
    assert b"Read me" not in settings.hailiq_db_path.read_bytes()


def test_speech_falls_back_with_the_next_providers_voice(api, web):
    """Move to the next provider on an error, and ask it for its own version of the voice.

    Args:
        api: API client.
        web: Fake internet.
    """
    web.answers["api.venice.ai"] = httpx.Response(503, json={"error": "busy"})
    web.answers["api.deepinfra.com"] = sound()
    r = say(api)
    assert r.status_code == 200 and r.headers["x-hailiq-model"] == DEEPINFRA.model
    assert [json.loads(c.content)["voice"] for c in web.calls] == ["af_sky", "af_bella"]


def test_bad_speech_request_does_not_fall_back(api, web, settings, caplog):
    """Give a provider's refusal back to the app at no cost, without logging its text.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    web.answers["api.venice.ai"] = httpx.Response(400, json={"error": "odd words: Read me"})
    r = say(api)
    assert r.status_code == 400 and "odd words" in r.json()["error"]["message"]
    assert len(web.calls) == 1 and "odd words" not in caplog.text
    assert logged(settings)["cost_usd"] == 0


def test_failure_that_may_have_been_billed_is_booked(api, web, settings):
    """Count the reservation when a provider breaks off, since it may still charge.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
    """
    web.answers["api.venice.ai"] = httpx.ReadTimeout("slow")
    web.answers["api.deepinfra.com"] = sound()
    assert say(api).status_code == 200
    price = len(TEXT) * 10 / 1e6
    expected = price * providers.ESTIMATE_MARGIN + price
    assert logged(settings)["cost_usd"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("alias", "fields", "used"),
    [
        ("azure-first", {"response_format": "flac"}, VENICE),  # Azure has no FLAC
        ("azure-first", {"input": "a" * 2001}, VENICE),  # over Azure's limit
        ("deepgram-first", {"speed": 1.5}, VENICE),  # Deepgram has no speed
    ],
)
def test_models_that_cannot_do_it_are_skipped(api, web, alias, fields, used):
    """Skip a model that can't honor the request instead of sending it something else.

    Args:
        api: API client.
        web: Fake internet.
        alias: Speech alias.
        fields: Request fields the first model can't take.
        used: Model that should answer.
    """
    web.answers["api.venice.ai"] = sound()
    r = say(api, alias, **fields)
    assert r.status_code == 200 and r.headers["x-hailiq-model"] == used.model
    assert len(web.calls) == 1


@pytest.mark.parametrize(
    ("alias", "fields", "code"),
    [
        ("voice", {"voice": "nobody"}, "voice_not_found"),
        ("speechify", {"speed": 2}, "speech_options_unavailable"),
        ("speechify", {"input": "a" * 2001}, "input_too_long"),
        ("fast", {}, "model_not_found"),
    ],
)
def test_unanswerable_speech_is_refused_before_any_call(api, web, alias, fields, code):
    """Say what is wrong when no model can take the request.

    Args:
        api: API client.
        web: Fake internet.
        alias: Alias to ask for.
        fields: Fields nothing can honor.
        code: Expected error code.
    """
    r = say(api, alias, **fields)
    assert r.status_code == 400 and r.json()["error"]["code"] == code
    assert web.calls == []


@pytest.mark.parametrize(
    "fields",
    [
        {"input": "   "},
        {"input": "a" * 4097},
        {"response_format": "ogg"},
        {"speed": 9},
        {"instructions": "whisper"},
        {"stream_format": "sse"},
    ],
)
def test_invalid_speech_fields(api, web, fields):
    """Refuse options HailIQ doesn't support instead of ignoring them.

    Args:
        api: API client.
        web: Fake internet.
        fields: Invalid field.
    """
    assert say(api, **fields).status_code == 400
    assert web.calls == []


def test_speech_respects_privacy_and_cost_mode(api, web):
    """Never send no-train text to a may-train provider, or paid work for a free app.

    Args:
        api: API client.
        web: Fake internet.
    """
    assert say(api, "azure").json()["error"]["code"] == "privacy_excluded_all"
    assert say(api, "voice", GOOD_KEY).json()["error"]["code"] == "no_models_available"
    r = say(api, "voice", GOOD_KEY, mode="paid")
    assert r.status_code == 403 and web.calls == []


def test_free_speech_costs_nothing(api, web, settings):
    """Answer a free app from a verified free model, at no cost.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
    """
    web.answers["eastus.tts.speech.microsoft.com"] = sound()
    assert say(api, "azure", GOOD_KEY).status_code == 200
    assert logged(settings) == {
        "endpoint": "speech",
        "status": "ok",
        "model_used": AZURE.model,
        "cost_usd": 0,
        "error": None,
    }


def test_paid_media_stops_at_the_cap(api, web):
    """Reserve the price first, and refuse with 402 when it doesn't fit under the cap.

    Args:
        api: API client.
        web: Fake internet.
    """
    api.app.state.gateway.catalog = replace(MEDIA_CATALOG, monthly_paid_cap_usd=0.0001)
    for r in (say(api), draw(api), listen(api, "nova")):
        assert r.status_code == 402 and r.json()["error"]["code"] == "paid_cap_reached"
    assert web.calls == []


def test_json_instead_of_audio_is_a_failure(api, web):
    """Try the next model when a provider answers 200 with an error in JSON.

    Args:
        api: API client.
        web: Fake internet.
    """
    web.answers["api.venice.ai"] = httpx.Response(200, json={"error": "oops"})
    web.answers["api.deepinfra.com"] = sound()
    assert say(api).headers["x-hailiq-model"] == DEEPINFRA.model


def test_models_list_shows_voices_and_kinds(api):
    """List speech and image aliases, with the voices an app can ask for.

    Args:
        api: API client.
    """
    items = {m["id"]: m for m in api.get("/v1/models", headers=auth()).json()["data"]}
    assert items["voice"]["kind"] == "speech" and items["voice"]["voices"] == ["guide"]
    assert items["picture"]["kind"] == "image" and "voices" not in items["picture"]


def test_azure_counts_markup_and_wide_characters():
    """Price Azure by its own rules, so the reservation isn't too small."""
    plain = speech.Speech("a & 猫", "guide")
    assert speech.characters(AZURE, plain) == len("a &amp; 猫") + 1
    assert speech.characters(VENICE, plain) == len("a & 猫")
    faster = replace(plain, speed=1.5)
    extra = len('<prosody rate="1.5"></prosody>')
    assert speech.characters(AZURE, faster) == speech.characters(AZURE, plain) + extra


# --- images -------------------------------------------------------------------------------


def b64(content):
    """Encode a fixture file.

    Args:
        content: File bytes.

    Returns:
        Base64 text.
    """
    return base64.b64encode(content).decode()


def test_venice_image(api, web, settings, caplog):
    """Pass Venice's options through, and return the image in OpenAI's shape.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    web.answers["api.venice.ai"] = httpx.Response(200, json={"data": [{"b64_json": b64(PNG)}]})
    r = draw(api, size="1536x1024", output_format="png", user="someone", n=1, quality=None)
    data = r.json()
    assert r.status_code == 200 and base64.b64decode(data["data"][0]["b64_json"]) == PNG
    assert data["output_format"] == "png" and data["model"] == VENICE_IMAGE.model
    (request,) = web.calls
    assert str(request.url) == "https://api.venice.ai/api/v1/images/generations"
    assert json.loads(request.content) == {
        "model": "paint-a",
        "prompt": "a red kite",
        "size": "1536x1024",
        "n": 1,
        "response_format": "b64_json",
        "output_format": "png",
        "moderation": "auto",
    }
    assert logged(settings)["cost_usd"] == pytest.approx(0.02)  # one price for every size
    assert "red kite" not in caplog.text


def test_deepinfra_image_is_priced_by_area(api, web, settings):
    """Fall back to DeepInfra, whose larger images cost more.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
    """
    web.answers["api.venice.ai"] = httpx.Response(429, json={})
    web.answers["api.deepinfra.com"] = httpx.Response(
        200, json={"data": [{"b64_json": "data:image/jpeg;base64," + b64(JPEG)}]}
    )
    r = draw(api, size="1536x1024")
    assert r.json()["output_format"] == "jpeg"
    assert web.calls[-1].url.path == "/v1/openai/images/generations"
    assert "moderation" not in json.loads(web.calls[-1].content)
    assert logged(settings)["cost_usd"] == pytest.approx(0.02 * 1.5)


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, json={"result": {"image": b64(JPEG)}, "success": True}),
        httpx.Response(200, content=JPEG, headers={"content-type": "image/jpeg"}),
    ],
)
def test_cloudflare_image(api, web, answer):
    """Read either way Cloudflare's image models answer.

    Args:
        api: API client.
        web: Fake internet.
        answer: Cloudflare's reply.
    """
    web.answers["api.cloudflare.com"] = answer
    r = draw(api, "edge-picture")
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == JPEG
    (request,) = web.calls
    assert request.url.path == f"/client/v4/accounts/{ACCOUNT}/ai/run/@cf/vendor/paint-c"
    assert json.loads(request.content) == {"prompt": "a red kite"}


@pytest.mark.parametrize(
    "fields",
    [
        {"n": 2},
        {"response_format": "url"},
        {"size": "4096x4096"},
        {"quality": "high"},
        {"background": "transparent"},
        {"stream": True},
        {"prompt": ""},
        {"style": "vivid"},
    ],
)
def test_invalid_image_fields(api, web, fields):
    """Refuse options HailIQ doesn't support instead of ignoring them.

    Args:
        api: API client.
        web: Fake internet.
        fields: Invalid field.
    """
    assert draw(api, **fields).status_code == 400
    assert web.calls == []


def test_image_limits_are_checked_before_any_call(api, web):
    """Refuse what no model behind the alias can make.

    Args:
        api: API client.
        web: Fake internet.
    """
    for fields in ({"size": "512x512"}, {"output_format": "png"}, {"moderation": "low"}):
        r = draw(api, "edge-picture", **fields)
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "image_options_unavailable"
    long = draw(api, "edge-picture", prompt="a" * 2049)
    assert long.json()["error"]["code"] == "input_too_long"
    assert web.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"data": [{"b64_json": "bm90IGFuIGltYWdl"}]},
        {"data": []},
        {"data": [{"b64_json": "%%%"}]},
        {"data": "x"},
    ],
)
def test_image_reply_without_an_image(api, web, body):
    """Treat a reply with no usable image as a provider failure.

    Args:
        api: API client.
        web: Fake internet.
        body: Broken reply.
    """
    web.answers["api.venice.ai"] = web.answers["api.deepinfra.com"] = httpx.Response(200, json=body)
    r = draw(api)
    assert r.status_code == 503 and r.json()["error"]["code"] == "all_models_failed"


def repaint(api, content=PNG, **fields):
    """Ask for a change to a picture.

    Args:
        api: API client.
        content: The picture to send, or None to leave it out.
        **fields: Form fields to add or replace.

    Returns:
        The HTTP response.
    """
    files = {"image": ("a.png", content)} if content is not None else {"other": ("a.png", PNG)}
    data = {"model": "repaint", "prompt": "a red kite"} | fields
    return api.post("/v1/images/edits", data=data, files=files, headers=auth(SCRIBE_KEY))


def test_venice_edit(api, web, settings, caplog):
    """Send the picture and the instruction to Venice, and return its file in OpenAI's shape.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    web.answers["api.venice.ai"] = httpx.Response(
        200, content=JPEG, headers={"content-type": "image/jpeg"}
    )
    r = repaint(api, size="1024x1536", output_format="jpeg", moderation="low", n="1")
    data = r.json()
    assert r.status_code == 200 and base64.b64decode(data["data"][0]["b64_json"]) == JPEG
    assert data["output_format"] == "jpeg" and data["model"] == VENICE_EDIT.model
    (request,) = web.calls
    assert str(request.url) == "https://api.venice.ai/api/v1/image/edit"
    assert json.loads(request.content) == {
        "model": "edit-a",
        "prompt": "a red kite",
        "image": b64(PNG),
        "output_format": "jpeg",
        "safe_mode": False,
        "aspect_ratio": "2:3",
    }
    assert logged(settings)["cost_usd"] == pytest.approx(0.02)
    assert "red kite" not in caplog.text and b64(PNG) not in caplog.text
    # Without a size the picture keeps its shape, and the filter is on unless asked otherwise.
    repaint(api)
    sent = json.loads(web.calls[-1].content)
    assert "aspect_ratio" not in sent and sent["safe_mode"] is True


def test_cloudflare_edit(free_api, web, settings):
    """Send Cloudflare the picture as a form, with the size it should make.

    Args:
        free_api: Gateway with free edits.
        web: Fake internet.
        settings: Settings naming the database.
    """
    web.answers["api.cloudflare.com"] = httpx.Response(200, json={"result": {"image": b64(JPEG)}})
    source = png(340, 511)
    r = repaint(free_api, source, model="edge-repaint", size="1024x1536")
    assert r.status_code == 200
    assert base64.b64decode(r.json()["data"][0]["b64_json"]) == JPEG
    (request,) = web.calls
    assert request.url.path == f"/client/v4/accounts/{ACCOUNT}/ai/run/@cf/vendor/edit-b"
    assert request.headers["content-type"].startswith("multipart/form-data")
    for name, value in (("prompt", "a red kite"), ("width", "1024"), ("height", "1536")):
        assert f'name="{name}"\r\n\r\n{value}\r\n'.encode() in request.content
    assert b'name="input_image_0"' in request.content and source in request.content
    assert b"Content-Type: image/png" in request.content
    assert logged(settings)["cost_usd"] == 0


def test_cloudflare_edit_limits(free_api, web):
    """Refuse what Cloudflare's edit models have no setting for, before any call.

    Args:
        free_api: Gateway with free edits.
        web: Fake internet.
    """
    square = {"size": "1024x1024"}
    for content, fields, reason in (
        (png(300, 300), {}, "needs a size"),
        (png(300, 300), square | {"output_format": "png"}, "output_format"),
        (png(300, 300), square | {"moderation": "low"}, "moderation"),
        (png(300, 512), square, "under 512x512"),
        (PNG, square, "under 512x512"),  # no size to be found in it
    ):
        r = repaint(free_api, content, model="edge-repaint", **fields)
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "image_options_unavailable"
        assert reason in r.json()["error"]["message"]
    assert web.calls == []


def test_a_large_picture_skips_cloudflare_only(free_api, web):
    """Let the next model behind the alias edit what Cloudflare can't take.

    Args:
        free_api: Gateway with free edits.
        web: Fake internet.
    """
    web.answers["api.venice.ai"] = httpx.Response(200, content=JPEG)
    r = repaint(free_api, png(512, 512), model="either", size="1024x1024", mode="free-first")
    assert r.status_code == 200 and r.json()["model"] == VENICE_EDIT.model
    assert [c.url.host for c in web.calls] == ["api.venice.ai"]


@pytest.mark.parametrize(
    ("content", "sides"),
    [
        (png(300, 200), (300, 200)),
        # An unrelated part and a padding byte come before the one with the size.
        (
            b"\xff\xd8\xff\xe0\x00\x04ab\xff\xff\xc2\x00\x11\x08\x00\xc8\x01\x2c\x03",
            (300, 200),
        ),
        (b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0\x2b\x01\0\xc7\0\0", (300, 200)),
        (b"RIFF\0\0\0\0WEBPVP8L\0\0\0\0\x2f\x2b\xc1\x31\0rest..", (300, 200)),
        (b"RIFF\0\0\0\0WEBPVP8 \0\0\0\0\0\0\0\x9d\x01\x2a\x2c\x41\xc8\0", (300, 200)),
        (JPEG, None),
        (PNG, None),
        (b"RIFF\0\0\0\0WEBPVP8X", None),
    ],
)
def test_dimensions(content, sides):
    """Read the size of each kind of picture an app may send.

    Args:
        content: Start of an image file.
        sides: Width and height, or None when they aren't there.
    """
    assert images.dimensions(content) == sides


@pytest.mark.parametrize(
    "fields",
    [
        {"content": None},
        {"content": b"not a picture"},
        {"n": "2"},
        {"size": "4096x4096"},
        {"size": "1792x1024"},  # a shape Venice doesn't make
        {"mask": "x"},
        {"prompt": ""},
        {"prompt": ["one", "two"]},
        {"model": "picture"},
        {"only_provider": "nobody"},
    ],
)
def test_invalid_edits(api, web, fields):
    """Refuse an edit HailIQ can't pass on, before any call.

    Args:
        api: API client.
        web: Fake internet.
        fields: What is wrong with it.
    """
    r = repaint(api, **fields)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert web.calls == []


def test_only_provider(api, web, provider):
    """Keep a request with the provider the app named, fallbacks included.

    Args:
        api: API client.
        web: Fake internet.
        provider: Fake chat provider.
    """
    web.answers["api.venice.ai"] = httpx.Response(429, json={})
    web.answers["api.deepinfra.com"] = httpx.Response(200, json={"data": [{"b64_json": b64(PNG)}]})
    # Venice fails and DeepInfra would answer, but the app allows only Venice.
    assert draw(api, only_provider="venice").status_code == 503
    assert [c.url.host for c in web.calls] == ["api.venice.ai"]
    assert draw(api, only_provider="deepinfra").status_code == 200
    assert web.calls[-1].url.host == "api.deepinfra.com"
    before = len(web.calls)
    r = draw(api, only_provider="cloudflare")
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_excluded_all"
    body = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
    for extra, header in (
        ({"only_provider": "venice"}, {}),
        ({}, {"X-HailIQ-Only-Provider": "venice"}),
    ):
        r = api.post("/v1/chat/completions", json=body | extra, headers=auth(SCRIBE_KEY) | header)
        assert r.json()["error"]["code"] == "provider_excluded_all"
    assert len(web.calls) == before


@pytest.mark.parametrize("value", ["", "  ", "nobody"])
def test_unusable_only_provider_on_a_transcription(api, web, transcriber, value):
    """Refuse a blank or unknown provider instead of sending the recording to any of them.

    Args:
        api: API client.
        web: Fake internet.
        transcriber: Fake LiteLLM transcription.
        value: What the app sent.
    """
    r = listen(api, "nova", only_provider=value)
    assert r.status_code == 400 and r.json()["error"]["param"] == "only_provider"
    assert web.calls == [] and transcriber.calls == []


def test_edit_takes_a_slot_before_reading_the_upload(api, web):
    """Turn an app at its limit away without parsing its picture, and hand slots back after errors.

    Args:
        api: API client.
        web: Fake internet.
    """
    slots = api.app.state.gateway.slots
    held = [slots.take("scribeiq") for _ in range(slots.limit)]
    # Read first, this upload would be a 400: it isn't a picture.
    assert repaint(api, content=b"not a picture").status_code == 429
    for release in held:
        release()
    assert repaint(api, content=b"not a picture").status_code == 400
    assert slots.busy["scribeiq"] == 0 and web.calls == []


def test_edit_probe_is_a_picture():
    """Give the model check a real picture to change."""
    item = check._probe_item(VENICE_EDIT)
    assert images.file_format(item.source) == "png" and item.source.endswith(b"IEND\xaeB`\x82")


def test_openai_sdk(api, web):
    """Serve the official SDK's speech and image calls unchanged.

    Args:
        api: API client.
        web: Fake internet.
    """
    sdk = OpenAI(base_url="http://testserver/v1", api_key=SCRIBE_KEY, http_client=api)
    web.answers["api.venice.ai"] = sound()
    spoken = sdk.audio.speech.create(model="voice", voice="guide", input=TEXT)
    assert spoken.content == AUDIO
    web.answers["api.venice.ai"] = httpx.Response(200, json={"data": [{"b64_json": b64(PNG)}]})
    made = sdk.images.generate(model="picture", prompt="a red kite", size="1024x1024")
    assert base64.b64decode(made.data[0].b64_json) == PNG and made.output_format == "png"
    web.answers["api.venice.ai"] = httpx.Response(200, content=PNG)
    edited = sdk.images.edit(model="repaint", image=("a.png", PNG), prompt="a red kite")
    assert base64.b64decode(edited.data[0].b64_json) == PNG
    edited = sdk.images.edit(model="repaint", image=[("a.png", PNG)], prompt="a red kite")
    assert base64.b64decode(edited.data[0].b64_json) == PNG


# --- transcription ------------------------------------------------------------------------

NOVA_REPLY = {
    "metadata": {"duration": 61.0},
    "results": {
        "channels": [
            {
                "detected_language": "en",
                "alternatives": [
                    {
                        "transcript": "Hello. Hi there.",
                        "words": [
                            {
                                "word": "hello",
                                "punctuated_word": "Hello.",
                                "start": 0.1,
                                "end": 0.5,
                                "speaker": 1,
                            },
                            {
                                "word": "hi",
                                "punctuated_word": "Hi",
                                "start": 0.6,
                                "end": 0.8,
                                "speaker": 0,
                            },
                            {
                                "word": "there",
                                "punctuated_word": "there.",
                                "start": 0.8,
                                "end": 1.0,
                                "speaker": 0,
                            },
                        ],
                    }
                ],
            }
        ]
    },
}


def test_deepgram_transcription_with_speakers(api, web, settings):
    """Send the file as it is, label speakers in order, and bill Deepgram's own duration.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
    """
    web.answers["api.deepgram.com"] = httpx.Response(200, json=NOVA_REPLY)
    upload = wav(60)
    r = listen(
        api, "nova", upload, diarize="true", **{"timestamp_granularities[]": ["word", "segment"]}
    )
    data = r.json()
    assert r.status_code == 200, data
    (request,) = web.calls
    assert request.content == upload and request.headers["content-type"] == "audio/wav"
    assert request.headers["authorization"] == "Token deepgram-test-key-1234"
    assert dict(request.url.params) == {
        "model": "nova-x",
        "smart_format": "true",
        "punctuate": "true",
        "mip_opt_out": "true",
        "detect_language": "true",
        "diarize_model": "latest",
    }
    assert data["text"] == "Hello. Hi there." and data["language"] == "en"
    assert [(w["word"], w["speaker"]) for w in data["words"]] == [
        ("Hello.", "speaker_0"),
        ("Hi", "speaker_1"),
        ("there.", "speaker_1"),
    ]
    assert [s["text"] for s in data["segments"]] == ["Hello.", "Hi there."]
    assert logged(settings)["cost_usd"] == pytest.approx(61 / 60 * 0.06)


def test_deepgram_without_speakers(api, web):
    """Leave speakers out when the app didn't ask, and use its language.

    Args:
        api: API client.
        web: Fake internet.
    """
    web.answers["api.deepgram.com"] = httpx.Response(200, json=NOVA_REPLY)
    data = listen(api, "nova", language="de", **{"timestamp_granularities[]": "word"}).json()
    assert "speaker" not in data["words"][0]
    params = web.calls[0].url.params
    assert params["language"] == "de" and "detect_language" not in params
    assert "diarize_model" not in params
    refused = listen(api, "nova", temperature="0.5")
    assert refused.json()["error"]["code"] == "audio_options_unavailable"


def test_cloudflare_transcription(api, web, settings):
    """Send the audio as base64 and collect the words from the segments.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
    """
    words = [{"word": " Hello", "start": 0.0, "end": 0.5}, {"word": " you", "start": 0.5, "end": 1}]
    segments = [{"start": 0.0, "end": 1.0, "text": " Hello you", "words": words}]
    result = {
        "text": "Hello you",
        "segments": segments,
        "transcription_info": {"language": "en", "duration": 60.0},
    }
    web.answers["api.cloudflare.com"] = httpx.Response(200, json={"result": result})
    upload = wav(60)
    wanted = {"timestamp_granularities[]": ["word", "segment"]}
    data = listen(api, "edge", upload, prompt="Names: Ada", language="en", **wanted).json()
    (request,) = web.calls
    assert request.url.path.endswith("/ai/run/@cf/vendor/whisper-x")
    assert json.loads(request.content) == {
        "audio": b64(upload),
        "task": "transcribe",
        "language": "en",
        "initial_prompt": "Names: Ada",
    }
    assert [w["word"] for w in data["words"]] == ["Hello", "you"]
    assert data["segments"] == [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hello you"}]
    assert logged(settings)["cost_usd"] == pytest.approx(0.06)


@pytest.fixture
def adapter(monkeypatch, web):
    """Run LiteLLM's real OpenAI adapter on the fake internet.

    Args:
        monkeypatch: Pytest fixture used to restore the real calls.
        web: Fake internet.

    Yields:
        Control while the adapter is in place.
    """
    monkeypatch.setattr(litellm, "acompletion", _REAL_ACOMPLETION)
    monkeypatch.setattr(litellm, "atranscription", _REAL_ATRANSCRIPTION)
    monkeypatch.setattr(litellm, "aclient_session", web.client())
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    # LiteLLM keeps clients it made: the next test must not get this one.
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_deepinfra_transcription(api, web, adapter, settings):
    """Reach DeepInfra's OpenAI-style endpoint with its own model name.

    Args:
        api: API client.
        web: Fake internet.
        adapter: Real LiteLLM on the fake internet.
        settings: Settings naming the database.
    """
    reply = {
        "text": "Hello",
        "duration": 60.0,
        "language": "en",
        "segments": [{"id": 0, "start": 0, "end": 1.0, "text": "Hello"}],
        "words": [{"word": "Hello", "start": 0.0, "end": 1.0}],
    }
    web.answers["api.deepinfra.com"] = httpx.Response(200, json=reply)
    r = listen(api, "deep")
    assert r.status_code == 200 and r.json()["segments"][0]["text"] == "Hello"
    (request,) = web.calls
    assert str(request.url) == "https://api.deepinfra.com/v1/openai/audio/transcriptions"
    assert request.headers["authorization"] == "Bearer deepinfra-test-key-1234"
    assert b"vendor/whisper-y" in request.content
    assert b'name="timestamp_granularities[]"' in request.content
    assert logged(settings)["cost_usd"] == pytest.approx(0.06)


@pytest.mark.parametrize(
    ("model", "url"),
    [
        ("deepinfra/vendor/chat-a", "https://api.deepinfra.com/v1/openai/chat/completions"),
        (
            "cloudflare/@cf/vendor/chat-b",
            f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/v1/chat/completions",
        ),
    ],
)
def test_chat_goes_to_the_providers_own_address(web, adapter, model, url):
    """Send chat to DeepInfra and Cloudflare in OpenAI's format, without Venice's extras.

    Args:
        web: Fake internet.
        adapter: Real LiteLLM on the fake internet.
        model: Catalog model.
        url: Endpoint it should reach.
    """
    message = {"role": "assistant", "content": "hello"}
    reply = {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }
    web.answers[httpx.URL(url).host] = httpx.Response(200, json=reply)
    entry = ModelEntry(model, "paid", "no-train", price=(1.0, 1.0))
    messages = [{"role": "user", "content": "hi"}]
    params = {"max_tokens": 5, "min_p": 0.1}
    call = providers.complete(entry, messages, params, "test-key", 5, detail=ACCOUNT)
    assert asyncio.run(call).choices[0].message.content == "hello"
    (request,) = web.calls
    assert str(request.url) == url and request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == model.split("/", 1)[1]
    assert not {"min_p", "venice_parameters"} & set(body)


def test_reservation_for_a_file_of_unknown_length():
    """Bound the cost by file size when the headers don't give an exact length."""
    assert transcribe.max_minutes(transcribe.Audio("a.wav", wav(60))) == pytest.approx(1.0)
    unknown = b"\x1aE\xdf\xa3 webm" + b"x" * 60_000
    minutes = len(unknown) / transcribe.MIN_BYTES_PER_SECOND / 60
    assert transcribe.max_minutes(transcribe.Audio("a.webm", unknown)) == pytest.approx(minutes)


def ogg(*flags):
    """Build an Ogg file from pages of 100 bytes.

    Args:
        *flags: Header flag of each page; 2 marks the first page of a recording.

    Returns:
        File bytes.
    """
    return b"".join(
        b"OggS\x00" + bytes([flag]) + bytes(20) + b"\x01" + b"\x64" + bytes(100) for flag in flags
    )


def mp3(covered, size):
    """Build the start of an MP3 whose length header covers part of the file.

    Args:
        covered: Bytes the header says there are.
        size: Real size in bytes.

    Returns:
        File bytes.
    """
    header = b"\xff\xfb" + bytes(30) + b"Xing" + (3).to_bytes(4, "big") + bytes(4)
    return (header + covered.to_bytes(4, "big")).ljust(size, b"\x00")


@pytest.mark.parametrize(
    ("content", "whole"),
    [
        (ogg(2, 0, 0), True),
        (ogg(2, 2, 0, 0), True),  # two streams side by side, not one after the other
        (ogg(2, 0, 2, 0), False),
        (ogg(2, 0) + b"junk" * 20, False),
        (mp3(50_000, 50_000), True),
        (mp3(50_000, 100_000), False),
        (wav(60), True),
        (wav(60) + wav(60), False),
    ],
)
def test_joined_recordings_are_reserved_by_size(monkeypatch, content, whole):
    """Don't trust a header length that covers only the first of several joined recordings.

    Args:
        monkeypatch: Pytest fixture used to fix the length read from the headers.
        content: File to measure.
        whole: Whether its headers account for all of it.
    """
    monkeypatch.setattr(transcribe.Audio, "seconds", lambda self: 60.0)
    minutes = 1.0 if whole else len(content) / transcribe.MIN_BYTES_PER_SECOND / 60
    assert transcribe.max_minutes(transcribe.Audio("a", content)) == pytest.approx(minutes)


def test_calls_that_trickle_are_cut_off(web):
    """End a call at its limit even when bytes keep arriving.

    Args:
        web: Fake internet.
    """

    async def trickle():
        """Send a byte at a time, never pausing long enough for an HTTP timeout.

        Yields:
            One byte.
        """
        while True:
            await asyncio.sleep(0.01)
            yield b"x"

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=trickle()))
    slow = caller("k", None, lambda: httpx.AsyncClient(transport=transport), timeout_s=0.1)
    with pytest.raises(litellm.Timeout):
        asyncio.run(providers.send(VENICE, speech.Speech("hi", "guide"), slow))


def test_unknown_duration_books_the_reservation(api, web, settings):
    """Keep the worst case booked when neither the file nor the provider gives a length.

    Args:
        api: API client.
        web: Fake internet.
        settings: Settings naming the database.
    """
    # A word near the start says nothing about how long the file is.
    words = [{"word": "Hi", "start": 0.0, "end": 0.5}]
    channel = {"alternatives": [{"transcript": "Hi", "words": words}]}
    web.answers["api.deepgram.com"] = httpx.Response(200, json={"results": {"channels": [channel]}})
    upload = b"\x1aE\xdf\xa3 webm" + b"x" * 60_000
    assert listen(api, "nova", upload).status_code == 200
    minutes = len(upload) / transcribe.MIN_BYTES_PER_SECOND / 60
    expected = minutes * 0.06 * providers.ESTIMATE_MARGIN
    assert logged(settings)["cost_usd"] == pytest.approx(expected)


# --- the shared HTTP call -----------------------------------------------------------------


def say_hi(web):
    """Make one small Venice call through the shared HTTP code.

    Args:
        web: Fake internet.

    Returns:
        The audio.
    """
    item = speech.Speech("hi", "guide")
    return asyncio.run(speech.call(VENICE, item, caller("k", None, web.client)))


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (httpx.Response(401, json={}), "auth_failed"),
        (httpx.Response(402, json={}), "no_credit"),
        (httpx.Response(403, json={}), "not_permitted"),
        (httpx.Response(404, json={}), "not_found"),
        (httpx.Response(429, json={}), "rate_limited"),
        (httpx.Response(500, text="<html>"), "provider_error"),
        (httpx.Response(200, content=b""), "provider_error"),
        (httpx.ConnectError("no route"), "provider_error"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.Response(422, json={"detail": "bad voice"}), "bad_request"),
    ],
)
def test_failures_are_classified(web, answer, outcome):
    """Give every kind of failure the outcome that decides about fallback and cooldown.

    Args:
        web: Fake internet.
        answer: What the provider does.
        outcome: Expected classification.
    """
    web.answers["api.venice.ai"] = answer
    with pytest.raises(Exception) as caught:  # noqa: PT011 - the type is what classify() reads
        asyncio.run(
            speech.call(VENICE, speech.Speech("hi", "guide"), caller("k", None, web.client))
        )
    assert providers.classify(caught.value, VENICE).outcome == outcome


def test_redirects_are_not_followed(web):
    """Never hand a key to the host a redirect names.

    Args:
        web: Fake internet.
    """
    web.answers["api.venice.ai"] = httpx.Response(307, headers={"location": "https://evil.test/"})
    with pytest.raises(media.ProviderHTTPError):
        asyncio.run(
            speech.call(VENICE, speech.Speech("hi", "guide"), caller("k", None, web.client))
        )
    assert len(web.calls) == 1


def test_huge_replies_are_cut_off(web, monkeypatch):
    """Stop reading a reply over the limit instead of filling the memory.

    Args:
        web: Fake internet.
        monkeypatch: Pytest fixture used to lower the limit.
    """
    monkeypatch.setattr(media, "MAX_REPLY_BYTES", 4)
    web.answers["api.venice.ai"] = sound()
    with pytest.raises(litellm.APIError):
        asyncio.run(
            speech.call(VENICE, speech.Speech("hi", "guide"), caller("k", None, web.client))
        )


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"error": {"message": "one"}}, "one"),
        ({"errors": [{"code": 1, "message": "two"}]}, "two"),
        ({"err_msg": "three"}, "three"),
        ({"detail": [{"loc": []}]}, "no explanation given"),
        ([], "no explanation given"),
    ],
)
def test_error_explanations(body, message):
    """Find each provider's explanation, or say there is none.

    Args:
        body: Error reply.
        message: Expected explanation.
    """
    assert media._explain(json.dumps(body).encode()) == message


# --- models.yaml --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "fields", "message"),
    [
        ("speech", {"price": {"characters": 1}}, "needs voices"),
        ("speech", {"voices": {"a": "b"}}, "needs price"),
        ("speech", {"voices": {"a": "b"}, "price": {"image": 1}}, "price needs characters"),
        ("speech", {"voices": {"a": "b"}, "price": {"characters": 0}}, "above 0"),
        ("speech", {"voices": {"a": 'x"/><b'}, "price": {"characters": 1}}, "characters HailIQ"),
        ("speech", {"voices": {}, "price": {"characters": 1}}, "needs voices"),
        ("image", {"price": {"image": 1}, "voices": {"a": "b"}}, "only applies to speech"),
        ("image", {"price": {"image": 1}, "tools": True}, "tools"),
        ("image", {}, "needs price"),
        ("image", {"tier": "free", "price": {"image": 1}}, "only applies to paid"),
        ("transcription", {}, "needs price"),
        (
            "edit",
            {"model": "cloudflare/x", "price": {"image": 0.01}},
            "only edit images on the free",
        ),
    ],
)
def test_bad_media_entries_are_refused(section, fields, message):
    """Reject a speech, image or audio model whose cost or voices aren't settled.

    Args:
        section: Part of models.yaml.
        fields: Entry fields to add.
        message: Expected explanation.
    """
    data = yaml.safe_load(EXAMPLE_MODELS.read_text())
    entry = {"model": "deepinfra/x", "tier": "paid", "data": "no-train"} | fields
    with pytest.raises(CatalogError, match=message):
        parse_catalog(data | {section: {"later": [entry]}})


def test_example_catalog_has_every_kind():
    """Keep a working example of each kind and each new provider."""
    catalog = parse_catalog(yaml.safe_load(EXAMPLE_MODELS.read_text()))
    used = {(e.kind, e.provider) for e in catalog.models()}
    assert {("speech", p) for p in KIND_PROVIDERS["speech"]} <= used
    assert {("image", p) for p in ("venice", "deepinfra", "cloudflare")} <= used
    assert {("edit", p) for p in ("venice", "cloudflare")} <= used
    assert {("transcription", p) for p in ("deepgram", "deepinfra", "cloudflare")} <= used
    assert {("chat", p) for p in ("venice", "deepinfra", "cloudflare")} <= used


# --- hailiq-check-models ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "cost"), [(VENICE, 3 * 10 / 1e6), (VENICE_IMAGE, 0.02), (NOVA, 61 / 60 * 0.06)]
)
def test_probe_of_a_paid_media_model(api, web, settings, ledger, monkeypatch, entry, cost):
    """Probe with the smallest request, and record what it cost.

    Args:
        api: API client, which sets the keys.
        web: Fake internet.
        settings: Isolated gateway settings.
        ledger: Isolated request log.
        monkeypatch: Pytest fixture used to route the checker to the fake internet.
        entry: Paid model to probe.
        cost: What the provider charges for the probe.
    """
    web.answers["api.venice.ai"] = (
        sound()
        if entry.kind == "speech"
        else httpx.Response(200, json={"data": [{"b64_json": b64(PNG)}]})
    )
    web.answers["api.deepgram.com"] = httpx.Response(200, json=NOVA_REPLY)
    fake_httpx = SimpleNamespace(AsyncClient=lambda **kwargs: web.client())
    monkeypatch.setattr(check, "httpx", fake_httpx)
    result = asyncio.run(check._check(entry, settings, 5, catalog=MEDIA_CATALOG, ledger=ledger))
    assert result.outcome == "ok" and len(web.calls) == 1
    assert logged(settings)["endpoint"] == entry.kind
    assert logged(settings)["cost_usd"] == pytest.approx(cost)  # without the safety margin


def test_images_module_measures_area():
    """Count a larger image as more, and never less than one."""
    assert images.units(DEEPINFRA_IMAGE, images.Image("x", "512x512")) == 1
    assert images.units(DEEPINFRA_IMAGE, images.Image("x", "1024x1792")) == 1.75
    assert images.units(VENICE_IMAGE, images.Image("x", "1024x1792")) == 1
