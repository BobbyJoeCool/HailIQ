"""Voice design and speech from a clip: what DeepInfra is sent, and that no clip stays there.

The provider is a scripted httpx.MockTransport; the requests checked here follow DeepInfra's
documentation.
"""

import base64
import json
import logging
import re
from dataclasses import replace

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from hailiq import check, voices
from hailiq.catalog import CatalogError, ModelEntry, parse_catalog
from hailiq.cooldown import Cooldowns
from hailiq.main import create_app

from .conftest import GOOD_KEY, SCRIBE_KEY, auth
from .test_catalog import EXAMPLE_MODELS
from .test_elevenlabs import wav
from .test_media import MEDIA_CATALOG, logged, sound

TEXT = "The storm had been building all afternoon."
LOOKS = "A gravelly older man, slow and calm"
CLIP = wav(2)
SPOKEN = wav(1)


def model(kind, name, data="no-train"):
    """Build a paid entry at $10 per million characters.

    Args:
        kind: `design` or `clone`.
        name: DeepInfra's model name.
        data: Data policy.

    Returns:
        The catalog entry.
    """
    return ModelEntry(f"deepinfra/{name}", "paid", data, kind=kind, unit_price=10.0)


DESIGN = model("design", "vendor/design-a")
CLONE = model("clone", "vendor/clone-a")
CLONE_B = model("clone", "vendor/clone-b")
CATALOG = replace(
    MEDIA_CATALOG,
    design={"voice-design": (DESIGN,), "loose": (model("design", "vendor/x", "may-train"),)},
    clone={"voice-clone": (CLONE, CLONE_B)},
)


class DeepInfra:
    """A fake DeepInfra that stores voices, speaks and deletes."""

    def __init__(self):
        """Start with nothing stored and every call working."""
        self.calls: list[httpx.Request] = []
        self.stored: set[str] = set()
        self.speech = [sound(SPOKEN, "audio/wav")]
        self.added = httpx.Response(200, json={"user_id": "u", "voice_id": "v1", "name": "n"})
        self.delete_status = 200
        self.label = None  # the name the last clip was stored under

    def __call__(self, request):
        """Answer one request.

        Args:
            request: Outgoing HTTP request.

        Returns:
            The scripted response. The last speech answer repeats.

        Raises:
            Exception: The scripted failure.
        """
        request.read()
        self.calls.append(request)
        path = request.url.path
        if path == "/v1/voices/add":
            self.label = re.search(rb"hailiq-temporary-[0-9a-f]{32}", request.content)[0].decode()
            if isinstance(self.added, Exception) or self.added.status_code != 400:
                self.stored.add("v1")
            answer = self.added
        elif request.method == "GET":
            mine = [{"user_id": "u", "voice_id": v, "name": self.label} for v in self.stored]
            other = {"user_id": "u", "voice_id": "keep", "name": "the owner's own voice"}
            answer = httpx.Response(200, json={"voices": [other, *mine]})
        elif request.method == "DELETE":
            if self.delete_status == 200:
                self.stored.discard(path.rsplit("/", 1)[1])
            answer = httpx.Response(self.delete_status, json={})
        else:
            answer = self.speech.pop(0) if len(self.speech) > 1 else self.speech[0]
        if isinstance(answer, Exception):
            raise answer
        # A fresh response each time: httpx consumes the body.
        return httpx.Response(
            answer.status_code, headers=answer.headers, content=answer.content, request=request
        )

    def client(self):
        """Make a client that can only reach this fake.

        Returns:
            An HTTP client.
        """
        return httpx.AsyncClient(transport=httpx.MockTransport(self), follow_redirects=False)

    def paths(self):
        """List what was called.

        Returns:
            Method and path of each call, in order.
        """
        return [f"{c.method} {c.url.path}" for c in self.calls]


@pytest.fixture
def deep():
    """Provide a fake DeepInfra.

    Returns:
        The fake.
    """
    return DeepInfra()


@pytest.fixture
def api(settings, registry, ledger, clock, deep):
    """Create a gateway that can only reach the fake DeepInfra.

    Args:
        settings: Isolated gateway settings.
        registry: App registry; `scribeiq` may use paid models.
        ledger: Isolated request log.
        clock: Controllable clock for cooldowns.
        deep: Fake DeepInfra.

    Returns:
        An in-process API client.
    """
    settings.attach_keystore().set("deepinfra", "deepinfra-test-key-1234")
    app = create_app(settings, registry, CATALOG, ledger, Cooldowns(clock))
    app.state.gateway.http = deep.client
    return TestClient(app)


def design(api, key=SCRIBE_KEY, **fields):
    """Ask for a designed clip.

    Args:
        api: API client.
        key: App key.
        **fields: Fields to add or replace.

    Returns:
        The HTTP response.
    """
    body = {"model": "voice-design", "input": TEXT, "description": LOOKS} | fields
    return api.post("/v1/audio/voices/design", json=body, headers=auth(key))


def clone(api, key=SCRIBE_KEY, content=CLIP, **fields):
    """Ask for speech like a clip.

    Args:
        api: API client.
        key: App key.
        content: The clip, or None to leave it out.
        **fields: Form fields to add or replace.

    Returns:
        The HTTP response.
    """
    files = {"reference" if content is not None else "other": ("a.wav", content or CLIP)}
    data = {"model": "voice-clone", "input": TEXT} | fields
    return api.post("/v1/audio/speech/clone", data=data, files=files, headers=auth(key))


def test_design(api, deep, settings, caplog):
    """Send the description as the voice, return the WAV, and book its price without its content.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    r = design(api)
    assert r.status_code == 200 and r.content == SPOKEN
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["x-hailiq-provider"] == "deepinfra"
    (request,) = deep.calls
    assert str(request.url) == "https://api.deepinfra.com/v1/openai/audio/speech"
    assert json.loads(request.content) == {
        "model": "vendor/design-a",
        "input": TEXT,
        "voice": LOOKS,
        "response_format": "wav",
    }
    row = logged(settings)
    assert row["endpoint"] == "design" and row["model_used"] == DESIGN.model
    assert row["cost_usd"] == pytest.approx(len(TEXT) * 10 / 1e6)
    assert LOOKS not in caplog.text and TEXT not in caplog.text


def test_clone(api, deep, settings, caplog):
    """Store the clip, speak with its settings, and delete it again.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        settings: Settings naming the database.
        caplog: Captured log lines.
    """
    caplog.set_level(logging.DEBUG)
    r = clone(api, exaggeration="0.7", cfg="0")
    assert r.status_code == 200 and r.content == SPOKEN
    assert deep.paths() == [
        "POST /v1/voices/add",
        "POST /v1/inference/vendor/clone-a",
        "DELETE /v1/voices/v1",
    ]
    add, speak, remove = deep.calls
    assert CLIP in add.content and b'name="files"; filename="reference.wav"' in add.content
    assert json.loads(speak.content) == {
        "text": TEXT,
        "voice_id": "v1",
        "response_format": "wav",
        "exaggeration": 0.7,
        "cfg": 0.0,  # zero is a setting, not a missing one
    }
    assert {c.headers["authorization"] for c in deep.calls} == {"Bearer deepinfra-test-key-1234"}
    assert deep.stored == set()
    row = logged(settings)
    assert row["endpoint"] == "clone" and row["cost_usd"] == pytest.approx(len(TEXT) * 10 / 1e6)
    assert TEXT not in caplog.text


def test_clone_reads_audio_inside_json(api, deep):
    """Accept the JSON reply DeepInfra's own endpoint is documented to give.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    audio = "data:audio/wav;base64," + base64.b64encode(SPOKEN).decode()
    deep.speech = [httpx.Response(200, json={"audio": audio})]
    r = clone(api)
    assert r.status_code == 200 and r.content == SPOKEN
    sent = json.loads(deep.calls[1].content)
    assert "exaggeration" not in sent and "cfg" not in sent  # left to the model


@pytest.mark.parametrize(
    "failure",
    [httpx.Response(500, json={}), httpx.ReadTimeout("slow"), httpx.Response(200, json={})],
)
def test_failed_speech_deletes_the_clip_and_falls_back(api, deep, failure):
    """Clean up after a model that failed, then let the next one store its own copy.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        failure: What the first model does.
    """
    deep.speech = [failure, sound(SPOKEN, "audio/wav")]
    r = clone(api)
    assert r.status_code == 200 and r.headers["x-hailiq-attempts"] == "2"
    assert deep.paths() == [
        "POST /v1/voices/add",
        "POST /v1/inference/vendor/clone-a",
        "DELETE /v1/voices/v1",
        "POST /v1/voices/add",
        "POST /v1/inference/vendor/clone-b",
        "DELETE /v1/voices/v1",
    ]
    assert deep.stored == set()


def test_a_clip_that_stays_is_reported_without_failing_the_speech(api, deep, caplog):
    """Return the audio, and log which voice to delete by hand.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        caplog: Captured log lines.
    """
    deep.delete_status = 500
    assert clone(api).status_code == 200
    assert "delete voice v1 there" in caplog.text


@pytest.mark.parametrize("voice_id", [None, "", "../../v1/me", 7])
def test_unusable_voice_id(api, deep, voice_id):
    """Never build a URL from an ID that isn't one.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        voice_id: What the provider sent.
    """
    deep.added = httpx.Response(200, json={"voice_id": voice_id})
    assert clone(api).status_code >= 500
    # The clip was stored all the same, so it is found by its name and deleted.
    assert set(deep.paths()) == {
        "POST /v1/voices/add",
        "GET /v1/voices",
        "DELETE /v1/voices/v1",
    }
    assert deep.stored == set()


@pytest.mark.parametrize(
    "lost", [httpx.ReadTimeout("slow"), httpx.ReadError("cut"), httpx.Response(502, json={})]
)
def test_a_lost_upload_answer_still_deletes_the_clip(api, deep, lost):
    """Find a clip by its unique name when the provider stored it but the answer never came.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        lost: What came back instead of the voice's ID.
    """
    deep.added = lost
    assert clone(api).status_code >= 500
    assert "DELETE /v1/voices/v1" in deep.paths() and deep.stored == set()
    assert "DELETE /v1/voices/keep" not in deep.paths()


def test_a_clip_that_cant_be_found_is_reported_by_name(api, deep, caplog, monkeypatch):
    """Log the name to look for when the list can't be read.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        caplog: Captured log lines.
        monkeypatch: Replaces the lookup.
    """

    async def unreadable(caller, url):
        """Fail to read the list.

        Args:
            caller: Ignored.
            url: Ignored.

        Returns:
            None, always.
        """
        return None

    monkeypatch.setattr(voices.media, "look_up", unreadable)
    deep.added = httpx.ReadTimeout("slow")
    assert clone(api).status_code >= 500
    assert f"look for a voice named {deep.label}" in caplog.text


def test_a_refused_upload_needs_no_clean_up(api, deep):
    """Make no further calls when the provider said it stored nothing.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    deep.added = httpx.Response(400, json={"detail": "too short"})
    assert clone(api).status_code >= 400
    assert set(deep.paths()) == {"POST /v1/voices/add"}


@pytest.mark.parametrize("as_json", [True, False])
def test_audio_in_another_format_is_a_failure(api, deep, as_json):
    """Never label a WAV as the MP3 that was asked for; the next model may do better.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        as_json: Whether the audio comes inside JSON.
    """
    audio = "data:audio/wav;base64," + base64.b64encode(SPOKEN).decode()
    wrong = httpx.Response(200, json={"audio": audio}) if as_json else sound(SPOKEN)
    deep.speech = [wrong, sound(b"ID3 an mp3")]
    r = clone(api, response_format="mp3")
    assert r.status_code == 200 and r.content == b"ID3 an mp3"
    assert r.headers["x-hailiq-model"] == CLONE_B.model


@pytest.mark.parametrize(
    ("content", "kind"),
    [
        (b"ID3x", "mp3"),
        (b"\xff\xfbx", "mp3"),
        (b"OggSx", "opus"),
        (b"fLaCx", "flac"),
        (SPOKEN, "wav"),
        (b"\x01\x00\x02\x00", "pcm"),
    ],
)
def test_matches_knows_every_format(content, kind):
    """Accept each format as itself and as no other that can be told apart.

    Args:
        content: Start of the audio.
        kind: Its format.
    """
    accepted = {k for k in voices.FORMATS["deepinfra"] if voices.matches(content, k)}
    # An MP3 without a tag starts with bytes that are also an ordinary PCM sample.
    assert accepted - ({"pcm"} if content.startswith(b"\xff") else set()) == {kind}


def test_clone_takes_longer_texts_than_speech(api, deep):
    """Take as much text as the provider reads, and refuse more before the clip goes anywhere.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    assert clone(api, input="x" * 5001).status_code == 400
    assert deep.calls == []
    assert clone(api, input="x" * 5000).status_code == 200


def test_the_cap_stops_voices_before_any_call(api, deep):
    """Refuse with 402, without uploading the clip, when the price doesn't fit under the cap.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    api.app.state.gateway.catalog = replace(CATALOG, monthly_paid_cap_usd=0.0001)
    for ask in (design, clone):
        r = ask(api)
        assert r.status_code == 402 and r.json()["error"]["code"] == "paid_cap_reached"
    assert deep.calls == []


def test_a_cooling_model_gets_no_clip(api, deep):
    """Skip a model that just failed: its clip upload would be for nothing.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    deep.speech = [httpx.Response(500, json={}), sound(SPOKEN, "audio/wav")]
    assert clone(api).headers["x-hailiq-attempts"] == "2"
    deep.calls.clear()
    r = clone(api)
    assert r.status_code == 200 and r.headers["x-hailiq-model"] == CLONE_B.model
    assert deep.paths() == [
        "POST /v1/voices/add",
        "POST /v1/inference/vendor/clone-b",
        "DELETE /v1/voices/v1",
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"content": None},
        {"content": b"not audio"},
        {"input": "  "},
        {"exaggeration": "loud"},
        {"exaggeration": "1.5"},  # allowed by HailIQ, but more than DeepInfra takes
        {"cfg": "-0.1"},
        {"cfg": "nan"},
        {"response_format": "aac"},  # a format DeepInfra doesn't make
        {"voice": "guide"},
        {"model": "voice-design"},
    ],
)
def test_invalid_clones(api, deep, fields):
    """Refuse what can't be passed on, before the clip goes anywhere.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        fields: What is wrong with it.
    """
    r = clone(api, **fields)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert deep.calls == []


@pytest.mark.parametrize(
    "fields",
    [
        {"description": " "},
        {"description": "x" * (voices.MAX_DESCRIPTION + 1)},
        {"input": "x" * 4001},
        {"input": ""},
        {"voice": "guide"},
        {"model": "voice-clone"},
    ],
)
def test_invalid_designs(api, deep, fields):
    """Refuse a design that can't be passed on, before any call.

    Args:
        api: API client.
        deep: Fake DeepInfra.
        fields: What is wrong with it.
    """
    assert design(api, **fields).status_code == 400
    assert deep.calls == []


def test_modes_and_privacy_apply(api, deep):
    """Hold both kinds to the same rules as every other request.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    for ask in (design, clone):
        assert ask(api, mode="free").status_code >= 400
        assert ask(api, key=GOOD_KEY, mode="paid").status_code >= 400  # may not use paid models
    r = design(api, model="loose", mode="paid", privacy="no-train")
    assert r.status_code == 503
    assert deep.calls == []


def test_models_lists_both_kinds(api):
    """Let an app see which tiers it can offer for each kind.

    Args:
        api: API client.
    """
    data = api.get("/v1/models", headers=auth(SCRIBE_KEY)).json()["data"]
    listed = {m["id"]: m for m in data}
    assert listed["voice-design"]["kind"] == "design"
    assert listed["voice-clone"]["kind"] == "clone"
    assert listed["voice-clone"]["models"][0]["tier"] == "paid"


def test_models_says_whether_the_app_may_use_paid_ones(api):
    """Let an app tell a listed paid model from one its key may use.

    Args:
        api: API client.
    """
    for key, allowed in ((GOOD_KEY, False), (SCRIBE_KEY, True)):
        assert api.get("/v1/models", headers=auth(key)).json()["paid_allowed"] is allowed


def test_clone_takes_a_slot_before_reading_the_upload(api, deep):
    """Turn an app at its limit away without parsing its clip.

    Args:
        api: API client.
        deep: Fake DeepInfra.
    """
    slots = api.app.state.gateway.slots
    held = [slots.take("scribeiq") for _ in range(slots.limit)]
    assert clone(api, content=b"not audio").status_code == 429
    for release in held:
        release()
    assert clone(api, content=b"not audio").status_code == 400
    assert slots.busy["scribeiq"] == 0 and deep.calls == []


@pytest.mark.parametrize(
    ("content", "kind"),
    [
        (CLIP, "wav"),
        (b"ID3\x04rest", "mp3"),
        (b"\xff\xfbrest", "mp3"),
        (b"\xff\xf1rest", None),  # AAC
        (b"\xff", None),
        (b"", None),
    ],
)
def test_audio_type(content, kind):
    """Tell the two accepted kinds of file from everything else.

    Args:
        content: Start of a file.
        kind: What it is.
    """
    assert voices.audio_type(content) == kind


def test_probes():
    """Give the model check a voice to design and a clip with sound in it."""
    assert check._probe_item(DESIGN).description
    clip = check._probe_item(CLONE).reference
    assert voices.audio_type(clip) == "wav" and any(clip[100:200])


def test_catalog_sections():
    """Read both sections, and refuse a paid model without a price or from another provider."""
    example = yaml.safe_load(EXAMPLE_MODELS.read_text())
    entry = {"model": "deepinfra/v/d", "tier": "paid", "data": "no-train"}
    priced = entry | {"price": {"characters": 20}}
    catalog = parse_catalog(example | {"design": {"my-design": [priced]}})
    assert catalog.design["my-design"][0].unit_price == 20
    for bad in (entry, priced | {"model": "venice/x"}):
        with pytest.raises(CatalogError):
            parse_catalog(example | {"clone": {"my-clone": [bad]}})
