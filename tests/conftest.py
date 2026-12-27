"""Shared fixtures for offline gateway and provider tests."""

import httpx
import litellm
import pytest
from fastapi.testclient import TestClient

from hailiq import media
from hailiq.apps import App, AppRegistry, hash_key
from hailiq.catalog import Catalog, CredentialProfile, CreditPlan, ModelEntry
from hailiq.config import Settings
from hailiq.cooldown import Cooldowns
from hailiq.db import Ledger
from hailiq.main import create_app

# Paid calls need a known price (they are refused otherwise), so give the fake one a price.
litellm.register_model(
    {
        "openai/gpt-paid": {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "litellm_provider": "openai",
            "mode": "chat",
        }
    }
)

GOOD_KEY = "hq_test-good-key"
SCRIBE_KEY = "hq_test-scribe-key"
DISABLED_KEY = "hq_test-disabled-key"

GROQ = ModelEntry("groq/fast-a", "free", "no-train", credential="groq_free")
GROQ_B = ModelEntry("groq/fast-d", "free", "no-train", credential="groq_free")
GEMINI_TOOLS = ModelEntry(
    "gemini/tool-b", "free", "may-train", tools=True, credential="gemini_free"
)
GROQ_TOOLS = ModelEntry("groq/tool-a", "free", "no-train", tools=True, credential="groq_free")
OPENROUTER = ModelEntry(
    "openrouter/vendor/fast-b:free", "free", "may-train", credential="openrouter_free"
)
GEMINI = ModelEntry("gemini/fast-c", "free", "may-train", credential="gemini_free")
OPENAI = ModelEntry("openai/gpt-paid", "paid", "no-train")
WHISPER = ModelEntry(
    "groq/whisper-a",
    "free",
    "no-train",
    kind="transcription",
    credential="groq_free",
    transcription_capabilities=frozenset({"prompt"}),
)
WHISPER_B = ModelEntry(
    "groq/whisper-b",
    "free",
    "no-train",
    kind="transcription",
    credential="groq_free",
    transcription_capabilities=frozenset({"prompt"}),
)
GEMINI_STT = ModelEntry(
    "gemini/stt-open", "free", "may-train", kind="transcription", credential="gemini_free"
)
ELEVEN = ModelEntry(
    "elevenlabs/scribe-a",
    "free",
    "may-train",
    kind="transcription",
    credential="elevenlabs_free",
    transcription_capabilities=frozenset({"diarization", "num_speakers"}),
)
# 60 credits a minute, keep 1 minute (60 credits) unspent
ELEVEN_PLAN = CreditPlan(credits_per_minute=60.0, reserve_minutes=1.0)

CATALOG = Catalog(
    credentials={
        f"{provider}_free": CredentialProfile(provider, provider, True)
        for provider in ("groq", "gemini", "openrouter", "elevenlabs")
    },
    aliases={
        "fast": (GROQ, OPENROUTER, GEMINI, OPENAI),
        "open-only": (OPENROUTER,),
        "paid-only": (OPENAI,),
        "two-groq": (GROQ, GROQ_B),
        "tools": (OPENROUTER, GEMINI_TOOLS, GROQ_TOOLS),
    },
    transcription={
        "whisper": (WHISPER, WHISPER_B),
        "open-stt": (GEMINI_STT,),
        "scribe": (ELEVEN,),
        "whisper-then-scribe": (WHISPER, ELEVEN),
    },
    credit_plans={"elevenlabs": ELEVEN_PLAN},
    cooldown_seconds=300,
    request_timeout_seconds=30,
    monthly_paid_cap_usd=1.0,
)


class Clock:
    """Controllable monotonic clock used by cooldown, session and cache tests."""

    def __init__(self):
        """Start the fixture clock at a fixed monotonic time."""
        self.now = 1000.0

    def __call__(self):
        """Read the fixture clock's current value.

        Returns:
            The simulated time in seconds.
        """
        return self.now


@pytest.fixture
def settings(tmp_path):
    """Create local settings with verified billing for the synthetic provider routes.

    Args:
        tmp_path: Isolated fixture directory.

    Returns:
        Settings backed by a fixture-only private key store.
    """
    settings = Settings(
        _env_file=None,
        openrouter_api_key="sk-or-test",
        groq_api_key="gsk-test",
        gemini_api_key="gem-test",
        openai_api_key="sk-openai-test",
        elevenlabs_api_key="el-test",
        hailiq_config_dir=tmp_path,
        hailiq_db_path=tmp_path / "hailiq.db",
    )
    verify_catalog(settings, CATALOG)
    return settings


def verify_catalog(settings: Settings, catalog: Catalog) -> None:
    """Record synthetic billing verification for the fixture catalog.

    Args:
        settings: Isolated settings with artificial keys.
        catalog: Test catalog whose free endpoints are approved.
    """
    store = settings.attach_keystore()
    for name, profile in catalog.credentials.items():
        if profile.require_hard_zero_overage and store.get(profile.secret_ref):
            models = [entry.model for entry in catalog.models() if entry.credential == name]
            store.verify_free(profile.secret_ref, name, models)


@pytest.fixture
def registry():
    """Build the standard registry for app authentication and policy tests.

    Returns:
        A registry with two enabled apps and one disabled app.
    """
    return AppRegistry(
        [
            App("localdeviq", hash_key(GOOD_KEY), default_mode="free", default_privacy="open"),
            App(
                "scribeiq",
                hash_key(SCRIBE_KEY),
                default_mode="free-first",
                default_privacy="no-train",
                paid_allowed=True,
            ),
            App("oldapp", hash_key(DISABLED_KEY), enabled=False),
        ]
    )


@pytest.fixture
def clock():
    """Provide an independently controllable clock for each test.

    Returns:
        A clock initialized to the fixture's standard time.
    """
    return Clock()


@pytest.fixture
def ledger(settings):
    """Create a SQLite request log in the temporary data directory.

    Args:
        settings: Isolated gateway settings and temporary data paths.

    Returns:
        The initialized ledger.
    """
    return Ledger(settings.hailiq_db_path)


@pytest.fixture
def client(settings, registry, ledger, clock):
    """Create a gateway HTTP test client with the standard fixtures.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.

    Returns:
        An in-process client for testing the API.
    """
    app = create_app(settings, registry, CATALOG, ledger, Cooldowns(clock))
    return TestClient(app)


class Provider:
    """Stands in for the providers. Real LiteLLM builds the responses (mock_response)."""

    def __init__(self, real):
        """Initialize the completion spy and its per-model error script.

        Args:
            real: LiteLLM implementation used with mock responses to build real SDK objects.
        """
        self.real = real
        self.calls: list[dict] = []
        self.script: dict[str, Exception] = {}

    def fail(self, model: str, exc: Exception):
        """Script a failure for later requests to one model.

        Args:
            model: Provider-qualified model to fail
            exc: Exception to raise for that model.
        """
        self.script[model] = exc

    @property
    def models(self) -> list[str]:
        """List the models called by the completion spy.

        Returns:
            Model IDs in invocation order.
        """
        return [c["model"] for c in self.calls]

    async def __call__(self, **kwargs):
        """Record a completion request before returning a mock SDK result.

        Args:
            **kwargs: Provider completion keyword arguments, including the requested model.

        Returns:
            A LiteLLM mock completion or stream.

        Raises:
            Exception: The injected exception for a scripted model.
        """
        self.calls.append(kwargs)
        model = kwargs["model"]
        if model in self.script:
            raise self.script[model]
        return await self.real(
            model=model,
            messages=kwargs["messages"],
            stream=kwargs.get("stream", False),
            mock_response=f"Hi from {model}",
        )


_REAL_ACOMPLETION = litellm.acompletion
_REAL_ATRANSCRIPTION = litellm.atranscription

TRANSCRIPT = {
    "text": " Hello there. General Kenobi.",
    "task": "transcribe",
    "language": "english",
    "duration": 2.5,
    "segments": [
        {"id": 0, "start": 0.0, "end": 1.2, "text": " Hello there.", "avg_logprob": -0.2},
        {"id": 1, "start": 1.3, "end": 2.5, "text": " General Kenobi.", "avg_logprob": -0.3},
    ],
    "words": [
        {"word": "Hello", "start": 0.0, "end": 0.5},
        {"word": "there.", "start": 0.6, "end": 1.2},
        {"word": "General", "start": 1.3, "end": 1.9},
        {"word": "Kenobi.", "start": 2.0, "end": 2.5},
    ],
}


class Transcriber:
    """Stands in for transcription providers: real LiteLLM response objects, Groq's shape."""

    def __init__(self):
        """Initialize the upload spy and its per-model error script."""
        self.calls: list[dict] = []
        self.script: dict[str, Exception] = {}

    def fail(self, model: str, exc: Exception):
        """Script the next transcription outcomes for one model.

        Args:
            model: Model to fail
            exc: Exception raised when that model is attempted.
        """
        self.script[model] = exc

    @property
    def models(self) -> list[str]:
        """Read model IDs recorded by the upload spy.

        Returns:
            Model IDs in invocation order.
        """
        return [c["model"] for c in self.calls]

    async def __call__(self, **kwargs):
        """Snapshot the upload during dispatch and simulate a provider's response.

        Args:
            **kwargs: LiteLLM transcription parameters.

        Returns:
            Scripted transcription response.

        Raises:
            Exception: The injected transcription failure for the selected model.
        """
        filename, upload = kwargs["file"]
        content = upload if isinstance(upload, bytes) else upload.read()
        self.calls.append({**kwargs, "file": (filename, content)})
        if kwargs["model"] in self.script:
            raise self.script[kwargs["model"]]
        if kwargs["model"].startswith("elevenlabs/"):
            return elevenlabs_response()
        return litellm.TranscriptionResponse(**TRANSCRIPT)


# ElevenLabs' own reply. LiteLLM keeps it whole in hidden params and converts only the words.
ELEVEN_REPLY = {
    "language_code": "eng",
    "text": "Hello there. General Kenobi. You are a bold one.",
    "words": [
        {"text": "Hello", "start": 0.0, "end": 0.4, "type": "word", "speaker_id": "speaker_0"},
        {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing", "speaker_id": "speaker_0"},
        {"text": "there.", "start": 0.5, "end": 1.0, "type": "word", "speaker_id": "speaker_0"},
        {"text": "(laughs)", "start": 1.0, "end": 1.2, "type": "audio_event"},
        {"text": "General", "start": 1.3, "end": 1.8, "type": "word", "speaker_id": "speaker_1"},
        {"text": "Kenobi.", "start": 1.9, "end": 2.4, "type": "word", "speaker_id": "speaker_1"},
        {"text": "You", "start": 4.0, "end": 4.2, "type": "word", "speaker_id": "speaker_1"},
        {"text": "are", "start": 4.2, "end": 4.4, "type": "word", "speaker_id": "speaker_1"},
        {"text": "a", "start": 4.4, "end": 4.5, "type": "word", "speaker_id": "speaker_1"},
        {"text": "bold", "start": 4.5, "end": 4.8, "type": "word", "speaker_id": "speaker_1"},
        {"text": "one.", "start": 4.8, "end": 5.1, "type": "word", "speaker_id": "speaker_1"},
    ],
}


def elevenlabs_response():
    """Build a LiteLLM transcription result with ElevenLabs speaker metadata.

    Returns:
        A synthetic transcription response including raw provider words.
    """
    response = litellm.TranscriptionResponse(
        text=ELEVEN_REPLY["text"],
        task="transcribe",
        language="eng",
        words=[
            {"word": w["text"], "start": w["start"], "end": w["end"]}
            for w in ELEVEN_REPLY["words"]
            if w["type"] == "word"
        ],
    )
    response._hidden_params = {**ELEVEN_REPLY, "headers": {}}
    return response


@pytest.fixture(autouse=True)
def no_real_providers(monkeypatch):
    """Install offline guards for model calls and all HTTP transport in each test.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def refuse_litellm(**kwargs):
        """Fail immediately when a provider call escapes the test stub.

        Args:
            **kwargs: Unexpected provider call that was blocked.

        Raises:
            AssertionError: A test attempted to reach a live provider.
        """
        raise AssertionError(
            f"test called a real provider ({kwargs.get('model')}); use the `provider` fixture"
        )

    async def refuse_network(self, request):
        """Reject HTTP calls that did not use a mock transport.

        Args:
            request: Incoming ASGI request.

        Raises:
            AssertionError: The test attempted a live HTTP request.
        """
        raise AssertionError(f"test tried to reach {request.url.host}; use a mock transport")

    monkeypatch.setattr(litellm, "acompletion", refuse_litellm)
    monkeypatch.setattr(litellm, "atranscription", refuse_litellm)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_network)
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda self, request: refuse_network(self, request)
    )


@pytest.fixture
def provider(monkeypatch):
    """Install the synthetic chat completion spy.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.

    Returns:
        The spy with call history and configurable provider failures.
    """
    fake = Provider(_REAL_ACOMPLETION)
    monkeypatch.setattr(litellm, "acompletion", fake)
    return fake


@pytest.fixture
def transcriber(monkeypatch):
    """Install the synthetic transcription upload spy.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.

    Returns:
        The spy with call history and configurable provider failures.
    """
    fake = Transcriber()
    monkeypatch.setattr(litellm, "atranscription", fake)
    return fake


def err(cls, model="m", **extra):
    """Construct a LiteLLM error for routing classification tests.

    Args:
        model: Model involved in the synthetic error
        **extra: Additional values supplied to the fixture payload.

    Returns:
        The requested exception with provider and model metadata.
    """
    return cls(message="upstream said no", llm_provider=model.split("/")[0], model=model, **extra)


def auth(key: str = GOOD_KEY) -> dict[str, str]:
    """Build authorization headers for a test app request.

    Args:
        key: Fixture app credential.

    Returns:
        The bearer header for the supplied app key.
    """
    return {"Authorization": f"Bearer {key}"}


def caller(key: str, detail: str | None = None, http=None, timeout_s: float = 30) -> media.Caller:
    """Bundle fixture credentials for a direct provider call.

    Args:
        key: Provider credential.
        detail: Region or account ID, for providers that need one.
        http: Client factory, or None when the test's call goes through LiteLLM.
        timeout_s: Seconds the call may take.

    Returns:
        What providers.send() and the modules behind it take.
    """
    return media.Caller(key, detail, timeout_s, http or httpx.AsyncClient)
