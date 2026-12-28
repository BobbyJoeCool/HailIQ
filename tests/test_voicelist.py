"""Ready-made voices: reading each provider's list, and speaking with exactly the voice asked for.

Providers are a scripted httpx.MockTransport. The lists have the shape the real ones had on
Dec 28, 2026, cut down to a few voices.
"""

import asyncio
import io
import json
import logging
import time
import wave
import xml.etree.ElementTree as ET
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from hailiq import voicelist
from hailiq.apps import App, AppRegistry, hash_key
from hailiq.billing import free_routes
from hailiq.catalog import VOICE_PROVIDERS, CredentialProfile, CreditPlan, ModelEntry
from hailiq.cooldown import Cooldowns
from hailiq.main import create_app

from .conftest import GOOD_KEY, SCRIBE_KEY, auth, verify_catalog
from .test_media import ACCOUNT, AZURE, DEEPINFRA, GROQ, MEDIA_CATALOG, VENICE, logged

TEXT = "Read me <aloud> & well."
STRICT_KEY = "hq_test-strict-key"
SCRIBE = ModelEntry(
    "elevenlabs/scribe-a", "free", "may-train", kind="transcription", credential="elevenlabs_free"
)
CATALOG = replace(
    MEDIA_CATALOG,
    credentials={
        name: CredentialProfile(name.removesuffix("_free"), name.removesuffix("_free"), True)
        for name in ("azure_free", "elevenlabs_free", "groq_free", "speechify_free")
    },
    aliases={"fast": (GROQ,)},
    transcription={"scribe": (SCRIBE,)},
    speech={
        "azure": (AZURE,),
        "voice": (VENICE, DEEPINFRA),
        "speechify": (
            replace(
                AZURE,
                model="speechify/simba-x",
                credential="speechify_free",
                voices=(("guide", "harper"),),
            ),
        ),
    },
    credit_plans={"elevenlabs": CreditPlan(credits_per_minute=60.0, reserve_minutes=1.0)},
)

AVA = {
    "ShortName": "en-US-AvaNeural",
    "DisplayName": "Ava",
    "Gender": "Female",
    "Locale": "en-US",
    "SecondaryLocaleList": ["fr-FR"],
    "StyleList": ["cheerful", "sad"],
    "Status": "GA",
    "PreviewUrl": "https://ai.azure.com/ava.wav",
    "VoiceTag": {"VoicePersonalities": ["clear"], "Scenarios": ["general"]},
}
LISTS = {
    "eastus.tts.speech.microsoft.com/cognitiveservices/voices/list": [
        AVA,
        {"ShortName": "cs-CZ-Grant:MAI-Voice-2.1", "Locale": "cs-CZ", "Status": "Preview"},
        {"ShortName": "en-US-OldNeural", "Locale": "en-US", "Status": "Deprecated"},
        {"ShortName": "x\"/><break time='9s'/>", "Locale": "en-US", "Status": "GA"},
    ],
    "api.speechify.ai/v1/voices": {
        "voices": [
            {
                "id": "harper",
                "display_name": "Harper",
                "gender": "female",
                "locale": "en-US",
                "models": [
                    {"name": "simba-x", "languages": [{"locale": "en-US"}, {"locale": "es-MX"}]},
                    {"name": "simba-y", "languages": [{"locale": "en-US"}]},
                ],
                "tags": ["use-case:podcast"],
                "preview_audio": "http://not-secure.example/a.mp3",
            }
        ],
        "has_more": False,
        "next_cursor": None,
    },
    f"api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/models/search": {
        "result": [
            {
                "name": "@cf/deepgram/aura-2-es",
                "properties": [
                    {"property_id": "async_queue", "value": "true"},
                    {
                        "property_id": "price",
                        "value": [{"unit": "per 1k characters", "price": 0.03, "currency": "USD"}],
                    },
                ],
            }
        ]
    },
    f"api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/models/schema": {
        "result": {"input": {"properties": {"speaker": {"enum": ["luna", "zeus"]}}}}
    },
    "api.deepgram.com/v1/models": {
        "stt": [{"name": "nova"}],
        "tts": [
            {
                "name": "agathe",
                "canonical_name": "aura-2-agathe-fr",
                "architecture": "aura-2",
                "languages": ["fr", "fr-FR"],
                "metadata": {
                    "display_name": "Agathe",
                    "tags": ["feminine", "cheerful"],
                    "use_cases": ["Interview"],
                    "sample": "https://cdn.example/agathe.wav",
                },
            }
        ],
    },
    "api.deepinfra.com/models/list": [
        {
            "model_name": "hexgrad/Kokoro-82M",
            "type": "text-to-speech",
            "pricing": {"cents_per_input_chars": 0.0001},
            "deprecated": None,
        },
        {
            "model_name": "vendor/zero",
            "type": "text-to-speech",
            "pricing": {"cents_per_input_chars": 0.0},
        },
        {"model_name": "vendor/retired", "type": "text-to-speech", "deprecated": 1_700_000_000},
        {"model_name": "vendor/chat", "type": "text-generation"},
    ],
    "api.deepinfra.com/models/hexgrad/Kokoro-82M": {
        "in_schema": {
            "definitions": {
                "KokoroTtsVoice": {"enum": ["bf_emma"]},
                "TtsResponseFormat": {"enum": ["mp3"]},
            }
        }
    },
    "api.deepinfra.com/models/vendor/zero": {
        "in_schema": {"definitions": {"ZeroVoice": {"enum": ["Vivian"]}}}
    },
    "api.elevenlabs.io/v1/models": [
        {
            "model_id": "eleven_v4",
            "can_do_text_to_speech": True,
            "languages": [{"language_id": "en"}, {"language_id": "fr"}],
            "model_rates": {"character_cost_multiplier": 1.0},
        },
        {
            "model_id": "eleven_flash",
            "can_do_text_to_speech": True,
            "model_rates": {"character_cost_multiplier": 0.5},
        },
        {"model_id": "eleven_sts", "can_do_text_to_speech": False},
    ],
    "api.elevenlabs.io/v2/voices": {
        "voices": [
            {
                "voice_id": "ZF6FPAbjXT4488VcRRnw",
                "name": "Amelia",
                "labels": {"language": "en", "accent": "british", "gender": "female"},
                "description": "A  bright\nvoice",
                "preview_url": "https://storage.example/amelia.mp3",
            }
        ],
        "has_more": False,
        "next_page_token": None,
    },
    "api.venice.ai/api/v1/models": {
        "data": [
            {
                "id": "tts-orpheus",
                "model_spec": {
                    "pricing": {"input": {"usd": 62.5}},
                    "supported_formats": ["wav"],
                    "voices": ["leo"],
                    "offline": False,
                },
            },
            {"id": "tts-down", "model_spec": {"voices": ["x"], "offline": True}},
        ]
    },
}


class Providers:
    """Every provider at once: lists by address, speech for any POST."""

    def __init__(self):
        """Start with every list readable and every call working."""
        self.lists = dict(LISTS)
        self.calls: list[httpx.Request] = []
        self.audio = httpx.Response(
            200, content=b"\x01\x00" * 100, headers={"content-type": "audio/pcm"}
        )
        self.credits_used = 0

    def __call__(self, request):
        """Answer one request.

        Args:
            request: Outgoing HTTP request.

        Returns:
            The scripted response.

        Raises:
            Exception: The scripted failure.
        """
        request.read()
        self.calls.append(request)
        path = request.url.host + request.url.path
        if path.endswith("/user/subscription"):
            answer = {"character_limit": 1000, "character_count": 0}
        elif path.endswith("/usage/character-stats"):
            answer = {"usage": {"TTS": [self.credits_used]}}
        elif request.method == "POST":
            answer = self.audio
        else:
            answer = self.lists[path]
            answer = answer(request) if callable(answer) else answer
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return httpx.Response(
                answer.status_code, headers=answer.headers, content=answer.content
            )
        return httpx.Response(200, json=answer)

    def client(self):
        """Make a client that can only reach these fakes.

        Returns:
            An HTTP client.
        """
        return httpx.AsyncClient(transport=httpx.MockTransport(self), follow_redirects=False)

    def spoken(self):
        """Pick out the calls that asked for speech.

        Returns:
            The POST requests, in order.
        """
        return [c for c in self.calls if c.method == "POST"]


@pytest.fixture
def world():
    """Provide the fake providers.

    Returns:
        The fakes.
    """
    return Providers()


def confirm(store, slot, catalog=CATALOG):
    """Tick Free for a key, as the dashboard does.

    Args:
        store: Key store.
        slot: Key slot.
        catalog: Catalog that decides what the tick covers.
    """
    store.set_billing(
        slot,
        identity=store.identities()[slot],
        free=True,
        limit_usd=None,
        routes=free_routes(slot, catalog),
    )


@pytest.fixture
def store(settings):
    """Set a key for every provider that has voices.

    Args:
        settings: Isolated gateway settings.

    Returns:
        The key store.
    """
    store = settings.attach_keystore()
    store.set("azure", "azure-test-key-1234", "eastus")
    store.set("cloudflare", "cloudflare-test-key-1234", ACCOUNT)
    for name in ("deepgram", "deepinfra", "elevenlabs", "speechify", "venice"):
        store.set(name, f"{name}-test-key-1234")
    for profile in CATALOG.credentials.values():
        if profile.secret_ref in store.identities():
            confirm(store, profile.secret_ref)
    return store


@pytest.fixture
def make(settings, store, ledger, clock, world):
    """Build gateways on the fakes.

    Args:
        settings: Isolated gateway settings.
        store: Key store with every key set.
        ledger: Isolated request log.
        clock: Controllable clock, used for the lists too.
        world: Fake providers.

    Returns:
        A function that takes a catalog and returns an API client.
    """
    apps = AppRegistry(
        [
            App("free-app", hash_key(GOOD_KEY), default_mode="free", default_privacy="open"),
            App(
                "paid-app",
                hash_key(SCRIBE_KEY),
                default_mode="free-first",
                default_privacy="open",
                paid_allowed=True,
            ),
            App("strict", hash_key(STRICT_KEY), default_privacy="no-train", min_privacy="no-train"),
        ]
    )

    def build(catalog=CATALOG):
        """Create one gateway.

        Args:
            catalog: Model catalog.

        Returns:
            An in-process API client.
        """
        app = create_app(settings, apps, catalog, ledger, Cooldowns(clock))
        app.state.gateway.http = world.client
        app.state.gateway.voice_lists.clock = clock
        return TestClient(app)

    return build


@pytest.fixture
def api(make):
    """Create a gateway with the standard catalog.

    Args:
        make: Gateway builder.

    Returns:
        An in-process API client.
    """
    return make()


def listed(api, key=SCRIBE_KEY, **params):
    """Read the voice list.

    Args:
        api: API client.
        key: App key.
        **params: Query parameters.

    Returns:
        The reply's voices by model and name, and the status of each provider.
    """
    r = api.get("/v1/audio/voices", params=params, headers=auth(key))
    assert r.status_code == 200, r.text
    body = r.json()
    status = {p["provider"]: p["status"] for p in body["providers"]}
    return {(v["model"], v["voice"]): v for v in body["data"]}, status


def say(api, model, voice, key=SCRIBE_KEY, **fields):
    """Ask for speech.

    Args:
        api: API client.
        model: Listed model, or an alias.
        voice: Listed voice.
        key: App key.
        **fields: Fields to add or replace.

    Returns:
        The HTTP response.
    """
    body = {"model": model, "input": TEXT, "voice": voice, "response_format": "wav"} | fields
    return api.post("/v1/audio/speech", json=body, headers=auth(key))


# --- the list ------------------------------------------------------------------------------


def test_every_provider_is_listed(api):
    """List every usable voice of every provider, each as may-train.

    Args:
        api: API client.
    """
    voices, status = listed(api)
    assert status == dict.fromkeys(voicelist.SOURCES, "ok")
    assert set(voices) == {
        ("azure/neural", "en-US-AvaNeural"),
        ("azure/neural", "cs-CZ-Grant:MAI-Voice-2.1"),
        ("speechify/simba-x", "harper"),
        ("speechify/simba-y", "harper"),
        ("cloudflare/@cf/deepgram/aura-2-es", "luna"),
        ("cloudflare/@cf/deepgram/aura-2-es", "zeus"),
        ("deepgram/aura-2", "agathe-fr"),
        ("deepinfra/hexgrad/Kokoro-82M", "bf_emma"),
        ("deepinfra/vendor/zero", "Vivian"),
        ("elevenlabs/eleven_v4", "ZF6FPAbjXT4488VcRRnw"),
        ("elevenlabs/eleven_flash", "ZF6FPAbjXT4488VcRRnw"),
        ("venice/tts-orpheus", "leo"),
    }
    assert {v["data"] for v in voices.values()} == {"may-train"}


def test_what_a_voice_says_about_itself(api):
    """Describe voices the same way whichever provider they come from.

    Args:
        api: API client.
    """
    voices, _ = listed(api)
    assert voices["azure/neural", "en-US-AvaNeural"] == {
        "model": "azure/neural",
        "voice": "en-US-AvaNeural",
        "name": "Ava",
        "provider": "azure",
        "language": "en-US",
        "multilingual": True,
        "gender": "female",
        "styles": ["cheerful", "sad"],
        "tags": ["clear", "general"],
        "description": None,
        "preview_url": "https://ai.azure.com/ava.wav",
        "formats": ["mp3", "opus", "wav", "pcm"],
        "max_characters": 2000,
        "tier": "free",
        "uses_credits": False,
        "price_per_million_characters": None,
        "data": "may-train",
        "usable": True,
        "reason": None,
    }
    agathe = voices["deepgram/aura-2", "agathe-fr"]
    assert (agathe["language"], agathe["gender"], agathe["multilingual"]) == (
        "fr-FR",
        "female",
        False,
    )
    assert agathe["tags"] == ["cheerful", "Interview"]
    emma = voices["deepinfra/hexgrad/Kokoro-82M", "bf_emma"]
    assert (emma["name"], emma["language"], emma["gender"]) == ("Emma", "en-GB", "female")
    assert emma["price_per_million_characters"] == pytest.approx(1.0)
    amelia = voices["elevenlabs/eleven_v4", "ZF6FPAbjXT4488VcRRnw"]
    assert amelia["description"] == "A bright voice" and amelia["uses_credits"]
    assert voices["venice/tts-orpheus", "leo"]["formats"] == ["wav"]
    assert voices["speechify/simba-x", "harper"]["preview_url"] is None  # not https
    assert voices["cloudflare/@cf/deepgram/aura-2-es", "luna"][
        "price_per_million_characters"
    ] == pytest.approx(30.0)


def test_who_can_use_what(api):
    """Mark each voice usable or not for the app that asks, with the reason.

    Args:
        api: API client.
    """
    paid, _ = listed(api)
    assert paid["deepinfra/vendor/zero", "Vivian"]["reason"] == "no_price"  # 0 isn't a price
    assert paid["deepgram/aura-2", "agathe-fr"]["reason"] == "no_price"
    assert paid["venice/tts-orpheus", "leo"]["usable"]
    free, _ = listed(api, GOOD_KEY)
    assert free["venice/tts-orpheus", "leo"]["reason"] == "paid_not_allowed"
    assert free["azure/neural", "en-US-AvaNeural"]["usable"]
    assert free["speechify/simba-y", "harper"]["usable"]
    strict, _ = listed(api, STRICT_KEY)
    assert {v["reason"] for v in strict.values()} == {"privacy_below_app_minimum"}


def test_only_one_provider(api, world):
    """Read only the provider that was asked for, and refuse one without voices.

    Args:
        api: API client.
        world: Fake providers.
    """
    voices, status = listed(api, provider="venice")
    assert set(status) == {"venice"} and len(voices) == 1
    assert {c.url.host for c in world.calls} == {"api.venice.ai"}
    r = api.get("/v1/audio/voices", params={"provider": "groq"}, headers=auth(GOOD_KEY))
    assert r.status_code == 400 and r.json()["error"]["param"] == "provider"
    assert api.get("/v1/audio/voices").status_code == 401


def test_pages_are_followed(api, world):
    """Read Speechify and ElevenLabs to the last page.

    Args:
        api: API client.
        world: Fake providers.
    """

    def paged(address, cursor, following):
        """Split a list into two pages.

        Args:
            address: Address of the list.
            cursor: Query parameter that carries the cursor.
            following: Field of the reply that holds the next cursor.

        Returns:
            A function that answers a request.
        """
        (only,) = LISTS[address]["voices"]
        key = "id" if "id" in only else "voice_id"

        def answer(request):
            """Give the page a request asks for.

            Args:
                request: Outgoing HTTP request.

            Returns:
                One page.
            """
            if request.url.params.get(cursor) == "two":
                return {"voices": [only | {key: "second"}], "has_more": False}
            return {"voices": [only], "has_more": True, following: "two"}

        return answer

    for address, cursor, following in (
        ("api.speechify.ai/v1/voices", "cursor", "next_cursor"),
        ("api.elevenlabs.io/v2/voices", "next_page_token", "next_page_token"),
    ):
        world.lists[address] = paged(address, cursor, following)
    voices, _ = listed(api)
    assert ("speechify/simba-x", "second") in voices
    assert ("elevenlabs/eleven_v4", "second") in voices


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (httpx.Response(401, json={"error": "bad key azure-test-key-1234"}), "rejected"),
        (httpx.Response(500), "unexpected"),
        (httpx.Response(200, content=b"<html>"), "unexpected"),
        ({"voices": "changed"}, "unexpected"),
        ([], "unexpected"),
        (httpx.ConnectError("no route"), "unreachable"),
        (httpx.ReadTimeout("slow"), "unreachable"),
    ],
)
def test_one_provider_down(api, world, caplog, answer, status):
    """List the others when one provider fails, say which one, and leak nothing.

    Args:
        api: API client.
        world: Fake providers.
        caplog: Captured log lines.
        answer: What Azure does.
        status: What the app is told.
    """
    caplog.set_level(logging.DEBUG)
    world.lists["eastus.tts.speech.microsoft.com/cognitiveservices/voices/list"] = answer
    voices, statuses = listed(api)
    assert statuses.pop("azure") == status and set(statuses.values()) == {"ok"}
    assert voices and not any(model.startswith("azure/") for model, _ in voices)
    assert "test-key" not in caplog.text
    r = say(api, "azure/neural", "en-US-AvaNeural")
    assert r.status_code == 503 and r.json()["error"]["code"] == "voice_list_unavailable"
    assert not world.spoken()


def test_a_list_is_kept_for_a_day(api, world, clock):
    """Read a list once a day; when that fails, keep the old one and try again after a minute.

    Args:
        api: API client.
        world: Fake providers.
        clock: Controllable clock.
    """
    listed(api, provider="venice")
    clock.now += voicelist.KEEP_SECONDS - 1
    listed(api, provider="venice")
    assert len(world.calls) == 1
    clock.now += 1
    good, world.lists["api.venice.ai/api/v1/models"] = (
        LISTS["api.venice.ai/api/v1/models"],
        httpx.Response(500),
    )
    voices, status = listed(api, provider="venice")
    assert status == {"venice": "unexpected"} and len(voices) == 1
    listed(api, provider="venice")
    assert len(world.calls) == 2  # not asked again right away
    world.lists["api.venice.ai/api/v1/models"] = good
    clock.now += voicelist.RETRY_SECONDS
    assert listed(api, provider="venice")[1] == {"venice": "ok"}


def test_a_new_or_missing_key(api, world, store):
    """Read again after the key changes, and never show the old account's voices.

    Args:
        api: API client.
        world: Fake providers.
        store: Key store.
    """
    listed(api, provider="venice")
    store.set("venice", "venice-other-key-1234")
    world.lists["api.venice.ai/api/v1/models"] = httpx.Response(401)
    assert listed(api, provider="venice") == ({}, {"venice": "rejected"})
    assert world.calls[-1].headers["authorization"] == "Bearer venice-other-key-1234"
    store.remove("venice")
    assert listed(api, provider="venice") == ({}, {"venice": "no_key"})


# --- speaking ------------------------------------------------------------------------------


def test_speak_with_a_style(api, world, settings, caplog):
    """Send exactly the listed voice and style, free, without logging the text.

    Args:
        api: API client.
        world: Fake providers.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    r = say(api, "azure/neural", "en-US-AvaNeural", GOOD_KEY, style="cheerful", speed=1.5)
    assert r.status_code == 200, r.text
    (call,) = world.spoken()
    root = ET.fromstring(call.content)  # noqa: S314 - HailIQ wrote it
    ns = {
        "s": "http://www.w3.org/2001/10/synthesis",
        "m": "https://www.w3.org/2001/mstts",
    }
    assert root.find("s:voice", ns).get("name") == "en-US-AvaNeural"
    style = root.find("s:voice/m:express-as", ns)
    assert style.get("style") == "cheerful"
    assert style.find("s:prosody", ns).text == TEXT
    row = logged(settings)
    assert row["model_used"] == "azure/neural" and row["cost_usd"] == 0
    assert "aloud" not in caplog.text


def test_speak_paid(api, world, settings):
    """Book a paid voice at the provider's listed price.

    Args:
        api: API client.
        world: Fake providers.
        settings: Settings naming the database.
    """
    assert say(api, "deepinfra/hexgrad/Kokoro-82M", "bf_emma").status_code == 200
    body = json.loads(world.spoken()[0].content)
    assert (body["model"], body["voice"]) == ("hexgrad/Kokoro-82M", "bf_emma")
    assert logged(settings)["cost_usd"] == pytest.approx(len(TEXT) * 1.0 / 1e6)


def test_a_failure_never_changes_the_voice(api, world):
    """Report a failed call instead of answering in another voice.

    Args:
        api: API client.
        world: Fake providers.
    """
    world.audio = httpx.Response(500)
    r = say(api, "azure/neural", "en-US-AvaNeural")
    assert r.status_code == 503 and r.json()["error"]["code"] == "all_models_failed"
    assert len(world.spoken()) == 1


@pytest.mark.parametrize(
    ("model", "voice", "fields", "status", "code"),
    [
        ("azure/neural", "nobody", {}, 400, "voice_not_found"),
        ("azure/other", "en-US-AvaNeural", {}, 400, "voice_not_found"),
        ("azure/neural", "en-US-OldNeural", {}, 400, "voice_not_found"),
        ("groq/fast-a", "x", {}, 400, "model_not_found"),
        ("azure/neural", "en-US-AvaNeural", {"style": "angry"}, 400, "speech_options_unavailable"),
        (
            "venice/tts-orpheus",
            "leo",
            {"response_format": "mp3"},
            400,
            "speech_options_unavailable",
        ),
        ("azure/neural", "en-US-AvaNeural", {"input": "a" * 2001}, 400, "input_too_long"),
        ("azure/neural", "en-US-AvaNeural", {"only_provider": "venice"}, 400, "invalid_request"),
        ("azure/neural", "en-US-AvaNeural", {"privacy": "no-train"}, 503, "privacy_excluded_all"),
        ("azure/neural", "en-US-AvaNeural", {"mode": "paid"}, 503, "no_models_available"),
        ("venice/tts-orpheus", "leo", {"mode": "free"}, 503, "no_models_available"),
        ("deepinfra/vendor/zero", "Vivian", {}, 503, "all_models_failed"),
        ("azure", "guide", {"style": "cheerful"}, 400, "invalid_request"),
    ],
)
def test_refused_before_anything_is_sent(api, world, model, voice, fields, status, code):
    """Send no text for a voice, option, privacy level or cost the request can't have.

    Args:
        api: API client.
        world: Fake providers.
        model: Requested model.
        voice: Requested voice.
        fields: Other request fields.
        status: Expected HTTP status.
        code: Expected error code.
    """
    r = say(api, model, voice, **fields)
    assert (r.status_code, r.json()["error"]["code"]) == (status, code), r.text
    assert not world.spoken()


def test_policy_of_the_app(api, world):
    """Hold listed voices to the app's own privacy minimum and paid permission.

    Args:
        api: API client.
        world: Fake providers.
    """
    r = say(api, "azure/neural", "en-US-AvaNeural", STRICT_KEY, privacy="open")
    assert r.status_code == 403
    r = say(api, "venice/tts-orpheus", "leo", GOOD_KEY, mode="paid")
    assert r.status_code == 403 and not world.spoken()


def test_free_needs_a_key_that_cant_be_charged(api, world, store, settings):
    """Stop free voices as soon as the key isn't confirmed free, instead of charging it.

    Args:
        api: API client.
        world: Fake providers.
        store: Key store.
        settings: Isolated gateway settings.
    """
    identity = store.identities()["azure"]
    store.set_billing("azure", identity=identity, free=False, limit_usd=None, routes={})
    voices, _ = listed(api, provider="azure")
    assert voices["azure/neural", "en-US-AvaNeural"]["reason"] == "billing_unverified"
    r = say(api, "azure/neural", "en-US-AvaNeural")
    assert r.status_code == 503 and not world.spoken()


def test_a_free_key_is_never_charged(api, world, store):
    """Refuse a paid voice on a key marked free.

    Args:
        api: API client.
        world: Fake providers.
        store: Key store.
    """
    identity = store.identities()["venice"]
    store.set_billing("venice", identity=identity, free=True, limit_usd=None, routes={})
    voices, _ = listed(api, provider="venice")
    assert voices["venice/tts-orpheus", "leo"]["reason"] == "key_is_free"
    assert say(api, "venice/tts-orpheus", "leo").status_code == 503
    assert not world.spoken()


# --- ElevenLabs: monthly credits -------------------------------------------------------------


def test_elevenlabs_speaks(api, world):
    """Check the credits, then speak, and put the bare samples in a WAV file.

    Args:
        api: API client.
        world: Fake providers.
    """
    r = say(api, "elevenlabs/eleven_v4", "ZF6FPAbjXT4488VcRRnw")
    assert r.status_code == 200, r.text
    with wave.open(io.BytesIO(r.content)) as file:
        assert (file.getframerate(), file.getnchannels(), file.getnframes()) == (24000, 1, 100)
    (call,) = world.spoken()
    assert call.url.path == "/v1/text-to-speech/ZF6FPAbjXT4488VcRRnw"
    assert call.url.params["output_format"] == "pcm_24000"
    assert call.headers["xi-api-key"] == "elevenlabs-test-key-1234"
    assert json.loads(call.content) == {"text": TEXT, "model_id": "eleven_v4"}
    assert [c.url.path for c in world.calls].index("/v1/user/subscription") < world.calls.index(
        call
    )


def test_elevenlabs_keeps_the_reserve(api, world):
    """Refuse text that would eat into the credits kept for transcription.

    Args:
        api: API client.
        world: Fake providers.
    """
    world.credits_used = 1000 - 60 - 50  # 60 is the reserve, so 50 are left to use
    r = say(api, "elevenlabs/eleven_v4", "ZF6FPAbjXT4488VcRRnw", input="a" * 51)
    assert r.status_code == 402
    assert r.json()["error"]["code"] == "provider_credits_exhausted"
    assert "needs about 51" in r.json()["error"]["message"]
    assert not world.spoken()
    # The faster model uses half a credit per character, so twice the text fits.
    r = say(api, "elevenlabs/eleven_flash", "ZF6FPAbjXT4488VcRRnw", input="a" * 100)
    assert r.status_code == 200
    # Those 50 stay held until ElevenLabs' own count catches up.
    r = say(api, "elevenlabs/eleven_flash", "ZF6FPAbjXT4488VcRRnw", input="aa")
    assert r.status_code == 402


def test_elevenlabs_needs_a_credit_plan(make, world):
    """Never speak through ElevenLabs without a way to check its credits.

    Args:
        make: Gateway builder.
        world: Fake providers.
    """
    api = make(replace(CATALOG, credit_plans={}))
    voices, _ = listed(api, provider="elevenlabs")
    assert {v["reason"] for v in voices.values()} == {"no_credit_plan"}
    r = say(api, "elevenlabs/eleven_v4", "ZF6FPAbjXT4488VcRRnw")
    assert r.status_code == 503 and r.json()["error"]["code"] == "no_credit_plan"
    assert not world.spoken()


# --- what the operator confirmed, and what the provider reported ------------------------------


def test_an_older_confirmation_doesnt_cover_voices(api, world, settings, store):
    """Ask for a new tick instead of stretching one from before HailIQ listed voices.

    Args:
        api: API client.
        world: Fake providers.
        settings: Isolated gateway settings.
        store: Key store.
    """
    verify_catalog(settings, CATALOG)  # confirms the catalog's models and nothing else
    assert store.is_free("azure")
    voices, _ = listed(api, provider="azure")
    assert {v["reason"] for v in voices.values()} == {"billing_unverified"}
    assert say(api, "azure/neural", "en-US-AvaNeural").status_code == 503
    assert not world.spoken()
    assert say(api, "azure", "guide").status_code == 200  # the alias goes on working
    confirm(store, "azure")
    assert say(api, "azure/neural", "en-US-AvaNeural").status_code == 200


def test_every_reader_is_covered_by_the_confirmation():
    """Keep the providers with a reader and the ones a Free tick asks about the same."""
    assert tuple(voicelist.SOURCES) == VOICE_PROVIDERS


def test_paid_speech_and_free_transcription_on_two_keys(make, world, store):
    """Bill a voice the way models.yaml bills speech, whatever else the provider does for free.

    Args:
        make: Gateway builder.
        world: Fake providers.
        store: Key store.
    """
    store.set("deepgram__paid", "deepgram-paid-key-1234")
    catalog = replace(
        CATALOG,
        credentials=CATALOG.credentials
        | {
            "deepgram_free": CredentialProfile("deepgram", "deepgram", True),
            "deepgram_paid": CredentialProfile("deepgram", "deepgram__paid", False),
        },
        transcription=CATALOG.transcription
        | {
            "nova": (
                ModelEntry(
                    "deepgram/nova",
                    "free",
                    "may-train",
                    kind="transcription",
                    credential="deepgram_free",
                ),
            )
        },
        speech=CATALOG.speech
        | {
            "deep": (
                ModelEntry(
                    "deepgram/aura-2",
                    "paid",
                    "may-train",
                    kind="speech",
                    credential="deepgram_paid",
                    unit_price=30.0,
                    voices=(("guide", "thalia-en"),),
                ),
            )
        },
    )
    confirm(store, "deepgram", catalog)
    api = make(catalog)
    voices, _ = listed(api, provider="deepgram")
    agathe = voices["deepgram/aura-2", "agathe-fr"]
    assert (agathe["tier"], agathe["price_per_million_characters"]) == ("paid", 30.0)
    assert say(api, "deepgram/aura-2", "agathe-fr", mode="paid").status_code == 200
    assert world.spoken()[0].headers["authorization"] == "Token deepgram-paid-key-1234"


@pytest.mark.parametrize("price", [0, -1, None, "62.5", True, float("inf"), float("nan")])
def test_a_price_that_isnt_one(price):
    """Never take a voice's price from something that isn't a positive number.

    Args:
        price: What the provider listed.
    """
    voice = voicelist.Voice("venice/tts-orpheus", "leo", "Leo", price=price)
    (kept,) = voicelist._tidy([voice]).values()
    assert kept.price is None


def test_a_zero_price_is_never_spoken_for_free(api, world):
    """Refuse a paid voice whose provider lists it at $0.

    Args:
        api: API client.
        world: Fake providers.
    """
    model = LISTS["api.venice.ai/api/v1/models"]["data"][0]
    spec = model["model_spec"] | {"pricing": {"input": {"usd": 0}}}
    world.lists["api.venice.ai/api/v1/models"] = {"data": [model | {"model_spec": spec}]}
    assert listed(api)[0]["venice/tts-orpheus", "leo"]["reason"] == "no_price"
    assert say(api, "venice/tts-orpheus", "leo").status_code == 503
    assert not world.spoken()


def test_an_old_price_is_not_used(make, world, clock):
    """Show old voices when the list can't be read, but don't spend money at their old price.

    Args:
        make: Gateway builder.
        world: Fake providers.
        clock: Controllable clock.
    """
    api = make()
    assert say(api, "venice/tts-orpheus", "leo").status_code == 200
    assert say(api, "azure/neural", "en-US-AvaNeural").status_code == 200
    clock.now += voicelist.KEEP_SECONDS
    for address in LISTS:
        world.lists[address] = httpx.Response(500)
    voices, _ = listed(api)
    leo = voices["venice/tts-orpheus", "leo"]
    assert (leo["usable"], leo["reason"]) == (False, "no_price")
    assert say(api, "venice/tts-orpheus", "leo").status_code == 503
    assert say(api, "azure/neural", "en-US-AvaNeural").status_code == 200  # free has no price
    assert len(world.spoken()) == 3


def test_one_model_that_cant_be_read(api, world, clock):
    """Go on with a provider's other models when the details of one can't be read.

    Args:
        api: API client.
        world: Fake providers.
        clock: Controllable clock.
    """
    address = "api.deepinfra.com/models/vendor/zero"
    world.lists[address] = httpx.Response(404)
    voices, status = listed(api, provider="deepinfra")
    assert status == {"deepinfra": "partial"}
    assert set(voices) == {("deepinfra/hexgrad/Kokoro-82M", "bf_emma")}
    assert say(api, "deepinfra/hexgrad/Kokoro-82M", "bf_emma").status_code == 200
    # HailIQ can't tell whether this voice exists, so it doesn't say that it doesn't.
    r = say(api, "deepinfra/vendor/zero", "Vivian")
    assert r.status_code == 503 and r.json()["error"]["code"] == "voice_list_unavailable"
    world.lists[address] = LISTS[address]
    clock.now += voicelist.RETRY_SECONDS
    assert listed(api, provider="deepinfra")[1] == {"deepinfra": "ok"}


def test_an_alias_with_the_name_of_a_listed_model(make, world):
    """Mark listed voices that an alias of the same name hides.

    Args:
        make: Gateway builder.
        world: Fake providers.
    """
    api = make(replace(CATALOG, speech=CATALOG.speech | {"azure/neural": (VENICE,)}))
    voices, _ = listed(api, provider="azure")
    assert {v["reason"] for v in voices.values()} == {"alias_has_this_name"}


def test_elevenlabs_without_transcription(make, world, store):
    """Speak with only a key, a credit plan and a free credential profile in models.yaml.

    Args:
        make: Gateway builder.
        world: Fake providers.
        store: Key store.
    """
    catalog = replace(CATALOG, transcription={})
    confirm(store, "elevenlabs", catalog)
    r = say(make(catalog), "elevenlabs/eleven_v4", "ZF6FPAbjXT4488VcRRnw")
    assert r.status_code == 200, r.text


def test_an_app_at_its_limit_waits_for_no_list(api, world):
    """Turn a request away before reading a provider's list when the app has too many running.

    Args:
        api: API client.
        world: Fake providers.
    """
    slots = api.app.state.gateway.slots
    held = [slots.take("paid-app") for _ in range(slots.limit)]
    assert say(api, "azure/neural", "en-US-AvaNeural").status_code == 429
    assert not world.calls
    for release in held:
        release()


def test_a_slow_list_counts_toward_the_deadline(make, world):
    """Give up at the request's own deadline when a provider's list hangs.

    Args:
        make: Gateway builder.
        world: Fake providers.
    """
    api = make(replace(CATALOG, total_timeout_seconds=0.2))

    class Hanging(httpx.AsyncBaseTransport):
        """A provider that never answers."""

        async def handle_async_request(self, request):
            """Wait far longer than the deadline.

            Args:
                request: Outgoing HTTP request.
            """
            await asyncio.sleep(30)

    api.app.state.gateway.http = lambda: httpx.AsyncClient(transport=Hanging())
    started = time.monotonic()
    r = say(api, "azure/neural", "en-US-AvaNeural")
    assert r.status_code == 503 and r.json()["error"]["code"] == "deadline"
    assert time.monotonic() - started < 5
