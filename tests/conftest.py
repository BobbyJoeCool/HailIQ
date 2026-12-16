import httpx
import litellm
import pytest
from fastapi.testclient import TestClient

from hailiq.apps import App, AppRegistry, hash_key
from hailiq.catalog import Catalog, ModelEntry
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

GROQ = ModelEntry("groq/fast-a", "free", "no-train")
GROQ_B = ModelEntry("groq/fast-d", "free", "no-train")
GEMINI_TOOLS = ModelEntry("gemini/tool-b", "free", "may-train", tools=True)
GROQ_TOOLS = ModelEntry("groq/tool-a", "free", "no-train", tools=True)
OPENROUTER = ModelEntry("openrouter/vendor/fast-b:free", "free", "may-train")
GEMINI = ModelEntry("gemini/fast-c", "free", "may-train")
OPENAI = ModelEntry("openai/gpt-paid", "paid", "no-train")
WHISPER = ModelEntry("groq/whisper-a", "free", "no-train", kind="transcription")
WHISPER_B = ModelEntry("groq/whisper-b", "free", "no-train", kind="transcription")
GEMINI_STT = ModelEntry("gemini/stt-open", "free", "may-train", kind="transcription")

CATALOG = Catalog(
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
    },
    cooldown_seconds=300,
    request_timeout_seconds=30,
    monthly_paid_cap_usd=1.0,
)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        openrouter_api_key="sk-or-test",
        groq_api_key="gsk-test",
        gemini_api_key="gem-test",
        openai_api_key="sk-openai-test",
        hailiq_config_dir=tmp_path,
        hailiq_db_path=tmp_path / "hailiq.db",
    )


@pytest.fixture
def registry():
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
    return Clock()


@pytest.fixture
def ledger(settings):
    return Ledger(settings.hailiq_db_path)


@pytest.fixture
def client(settings, registry, ledger, clock):
    app = create_app(settings, registry, CATALOG, ledger, Cooldowns(clock))
    return TestClient(app)


class Provider:
    """Stands in for the providers. Real LiteLLM builds the responses (mock_response)."""

    def __init__(self, real):
        self.real = real
        self.calls: list[dict] = []
        self.script: dict[str, Exception] = {}

    def fail(self, model: str, exc: Exception):
        self.script[model] = exc

    @property
    def models(self) -> list[str]:
        return [c["model"] for c in self.calls]

    async def __call__(self, **kwargs):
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
        self.calls: list[dict] = []
        self.script: dict[str, Exception] = {}

    def fail(self, model: str, exc: Exception):
        self.script[model] = exc

    @property
    def models(self) -> list[str]:
        return [c["model"] for c in self.calls]

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["model"] in self.script:
            raise self.script[kwargs["model"]]
        return litellm.TranscriptionResponse(**TRANSCRIPT)


@pytest.fixture(autouse=True)
def no_real_providers(monkeypatch):
    """Tests never call real providers. A test that reaches LiteLLM or the network without
    the `provider` fixture (or a mock transport) fails here instead of calling out."""

    async def refuse_litellm(**kwargs):
        raise AssertionError(
            f"test called a real provider ({kwargs.get('model')}); use the `provider` fixture"
        )

    async def refuse_network(self, request):
        raise AssertionError(f"test tried to reach {request.url.host}; use a mock transport")

    monkeypatch.setattr(litellm, "acompletion", refuse_litellm)
    monkeypatch.setattr(litellm, "atranscription", refuse_litellm)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_network)
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda self, request: refuse_network(self, request)
    )


@pytest.fixture
def provider(monkeypatch):
    fake = Provider(_REAL_ACOMPLETION)
    monkeypatch.setattr(litellm, "acompletion", fake)
    return fake


@pytest.fixture
def transcriber(monkeypatch):
    fake = Transcriber()
    monkeypatch.setattr(litellm, "atranscription", fake)
    return fake


def err(cls, model="m", **extra):
    return cls(message="upstream said no", llm_provider=model.split("/")[0], model=model, **extra)


def auth(key: str = GOOD_KEY) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}
