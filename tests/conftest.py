import pytest
from fastapi.testclient import TestClient

from hailiq.apps import App, AppRegistry, hash_key
from hailiq.config import Settings
from hailiq.main import create_app

GOOD_KEY = "hq_test-good-key"
DISABLED_KEY = "hq_test-disabled-key"
MODEL = "openrouter/test/model:free"


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        openrouter_api_key="sk-or-test",
        hailiq_phase1_model=MODEL,
        hailiq_config_dir=tmp_path,
    )


@pytest.fixture
def registry():
    return AppRegistry(
        [
            App("localdeviq", hash_key(GOOD_KEY)),
            App("oldapp", hash_key(DISABLED_KEY), enabled=False),
        ]
    )


@pytest.fixture
def client(settings, registry):
    return TestClient(create_app(settings, registry))


def auth(key: str = GOOD_KEY) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}
