"""Request limits, input validation and API edges (review findings 4, 7, 15, 18)."""

import asyncio

import httpx
import litellm
import pytest
from fastapi.testclient import TestClient

from hailiq.apps import App, AppRegistry, hash_key
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, OPENROUTER, auth, err

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


def post(client, **extra):
    """Submit the standard chat request with test-specific JSON fields.

    Args:
        client: HTTP client used for the operation.
        **extra: JSON request fields to override.

    Returns:
        The gateway response.
    """
    return client.post("/v1/chat/completions", json=BODY | extra, headers=auth())


# --- body size and concurrency ------------------------------------------------------------


def test_oversized_body_is_413_before_auth_or_parsing(settings, registry, ledger, provider):
    """Return HTTP 413 from the declared length before parsing or authenticating the request.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    settings.hailiq_max_request_bytes = 1000
    client = TestClient(create_app(settings, registry, CATALOG, ledger))
    big = BODY | {"messages": [{"role": "user", "content": "x" * 5000}]}
    r = client.post("/v1/chat/completions", json=big)  # no key at all
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"
    assert provider.calls == []


def test_oversized_chunked_body_is_413(settings, registry, ledger, provider):
    """Return HTTP 413 when an undeclared chat body crosses the streaming size limit.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    settings.hailiq_max_request_bytes = 1000
    client = TestClient(create_app(settings, registry, CATALOG, ledger))

    def chunks():
        """Build a chat request that crosses the body limit in multiple chunks.

        Yields:
            Consecutive JSON request fragments.
        """
        yield b'{"model": "fast", "messages": [{"role": "user", "content": "'
        for _ in range(50):
            yield b"x" * 100
        yield b'"}]}'

    r = client.post("/v1/chat/completions", content=chunks(), headers=auth())
    assert r.status_code == 413


def test_body_under_the_limit_still_works(client, provider):
    """Accept a valid chat completion body below the configured limit.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    assert post(client).status_code == 200


def test_too_many_in_flight_per_app_is_429(settings, registry, ledger, monkeypatch):
    """Enforce the per-app concurrency limit and release all acquired slots.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    settings.hailiq_max_inflight_per_app = 2

    async def acompletion(**kw):
        """Delay a provider failure so competing chat submissions occupy the app slots.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Raises:
            RateLimitError: Synthetic provider throttling after the delay.
        """
        await asyncio.sleep(0.05)
        raise err(litellm.RateLimitError, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    app = create_app(settings, registry, CATALOG, ledger)

    async def go():
        """Send concurrent chat requests through one application's gateway slots.

        Returns:
            Gateway responses from all submissions.
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await asyncio.gather(
                *(c.post("/v1/chat/completions", json=BODY, headers=auth()) for _ in range(4))
            )

    codes = sorted(r.status_code for r in asyncio.run(go()))
    assert codes.count(429) == 2
    assert app.state.gateway.slots.busy == {"localdeviq": 0}  # every slot handed back


def test_one_deadline_covers_every_fallback(settings, registry, ledger, monkeypatch):
    """Stop fallback when the shared chat deadline leaves too little time to start another attempt.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    import dataclasses

    calls = []

    async def acompletion(**kw):
        """Capture each attempt's timeout, pause and return a provider timeout.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Raises:
            Timeout: Synthetic timeout triggering fallback.
        """
        calls.append(kw["timeout"])
        await asyncio.sleep(0.6)
        raise err(litellm.Timeout, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    catalog = dataclasses.replace(CATALOG, total_timeout_seconds=2.0)
    client = TestClient(create_app(settings, registry, catalog, ledger))
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "deadline_exceeded"
    assert len(calls) == 2  # the third model never started: under 1 second left
    assert calls[0] <= 2.0 and calls[1] < calls[0]  # each attempt gets only what is left


# --- what a request may contain -----------------------------------------------------------


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        ({"logprobs": True}, "logprobs is not supported"),
        ({"logit_bias": {"50256": -100}}, "logit_bias is not supported"),
        ({"n": 9}, "n"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"messages": [{"role": "wizard", "content": "hi"}]}, "role"),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "http://169.254.169.254/x.png"},
                            }
                        ],
                    }
                ]
            },
            "inline data: URLs",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "file", "file": {"file_id": "x"}}]}
                ]
            },
            "not supported",
        ),
        ({"tools": [{"googleSearch": {}}]}, "tools[0]"),
        ({"tools": [{"type": "code_interpreter"}]}, "tools[0]"),
        ({"tools": [{"type": "function", "function": {"name": "f"}, "extra": 1}]}, "tools[0]"),
    ],
)
def test_unsupported_input_is_400_before_any_provider(client, provider, extra, needle):
    """Reject unsupported chat fields without sending a provider request.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        extra: Additional request fields supplied by this case.
        needle: Expected text in the returned error.
    """
    r = post(client, **extra)
    assert r.status_code == 400
    assert needle in r.json()["error"]["message"]
    assert provider.calls == []


def test_inline_images_and_text_parts_are_accepted(client, provider):
    """Forward valid inline image and text content to the selected chat model.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    content = [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]
    r = post(client, messages=[{"role": "user", "content": content}])
    assert r.status_code == 200


# --- per-app privacy floor (finding 15) ----------------------------------------------------


LOCKED_KEY = "hq_test-locked-key"


@pytest.fixture
def locked_client(settings, ledger):
    """Build a gateway client for an app whose privacy floor is no-train.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.

    Returns:
        Client configured with an app that cannot request open privacy.
    """
    registry = AppRegistry(
        [App("lensiq", hash_key(LOCKED_KEY), default_privacy="no-train", min_privacy="no-train")]
    )
    return TestClient(create_app(settings, registry, CATALOG, ledger))


def test_min_privacy_app_cannot_ask_for_open(locked_client, provider):
    """Enforce the app's no-train minimum for request body and header overrides.

    Args:
        locked_client: Gateway client for the app with a no-train privacy floor.
        provider: Stub chat provider with a programmable response and call history.
    """
    for how in (
        {"json": BODY | {"privacy": "open"}, "headers": auth(LOCKED_KEY)},
        {"json": BODY, "headers": auth(LOCKED_KEY) | {"X-HailIQ-Privacy": "open"}},
    ):
        r = locked_client.post("/v1/chat/completions", **how)
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "privacy_below_app_minimum"
    assert provider.calls == []
    ok = locked_client.post("/v1/chat/completions", json=BODY, headers=auth(LOCKED_KEY))
    assert ok.status_code == 200
    assert provider.models == [GROQ.model]  # no-train only


# --- OpenAI-shaped edges (finding 18) -------------------------------------------------------


def test_unexpected_error_is_a_plain_500_without_details(client, monkeypatch, caplog):
    """Return a sanitized HTTP 500 without exposing the synthetic exception diagnostic.

    Args:
        client: In-process HTTP client for the fixture gateway.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        caplog: Pytest capture fixture for gateway and server log records.
    """
    from hailiq import router

    canary = "zebra-" + str(7731)  # built at runtime: tracebacks show source lines

    async def boom(*a, **k):
        """Raise a failure containing synthetic sensitive diagnostics.

        Args:
            *a: Positional arguments received by the injected failure.
            **k: Keyword arguments received by the injected failure.

        Raises:
            RuntimeError: Synthetic error used to verify redaction.
        """
        raise RuntimeError(f"secret prompt text {canary}")

    monkeypatch.setattr(router, "run", boom)
    c = TestClient(client.app, raise_server_exceptions=False)
    r = c.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert canary not in r.text and canary not in caplog.text
    assert "RuntimeError" in caplog.text


def test_405_keeps_the_allow_header(client):
    """Preserve the Allow header when an HTTP method is unsupported.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    r = client.get("/v1/chat/completions", headers=auth())
    assert r.status_code == 405
    assert "POST" in r.headers["allow"]
    assert "error" in r.json()


def test_models_list_has_created(client):
    """Expose a creation timestamp on each API model listing entry.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    data = client.get("/v1/models", headers=auth()).json()["data"]
    assert all(isinstance(m["created"], int) for m in data)


def test_routing_rejections_are_counted_in_usage(client, ledger, provider):
    """Record early routing errors in the usage ledger.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    post(client, model="nope")
    post(client, mode="paid")  # localdeviq may not use paid
    import sqlite3

    with sqlite3.connect(ledger.path) as conn:
        errors = [e for (e,) in conn.execute("SELECT error FROM requests ORDER BY id")]
    assert errors == ["model_not_found", "paid_not_allowed"]


def test_request_id_on_success_and_error(client, provider):
    """Send a distinct request ID on both successful and rejected chat calls.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    ok = post(client)
    bad = post(client, model="nope")
    assert len(ok.headers["x-hailiq-request-id"]) == 12
    assert ok.headers["x-hailiq-request-id"] != bad.headers["x-hailiq-request-id"]
    assert OPENROUTER.model not in provider.models


@pytest.mark.parametrize("key, code", [(None, 401), ("same", 429), ("other", 429)])
def test_audio_admission_happens_before_the_upload_is_read(settings, registry, ledger, key, code):
    """Require auth and enforce app and host upload slots before receiving multipart data.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        key: Provider credential for the request.
        code: HTTP status or error code under test.
    """
    from tests.conftest import GOOD_KEY, SCRIBE_KEY

    settings.hailiq_max_inflight_per_app = 1
    settings.hailiq_max_audio_inflight = 1
    app = create_app(settings, registry, CATALOG, ledger)
    headers = {"Content-Type": "multipart/form-data; boundary=fixture"}

    async def go():
        """Pause one admitted multipart stream and send a competing upload."""
        reading = asyncio.Event()
        finish = asyncio.Event()

        async def held_body():
            """Signal that the first authenticated upload is inside the body reader.

            Yields:
                An empty multipart form terminator after the test releases the upload.
            """
            reading.set()
            await finish.wait()
            yield b"--fixture--\r\n"

        async def rejected_body():
            """Fail if a refused request advances its body iterator.

            Yields:
                No chunks because a read would fail the test.

            Raises:
                AssertionError: An upload rejected at admission was read.
            """
            raise AssertionError("refused upload consumed its body")
            yield b""  # pragma: no cover - generator form for httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            first = asyncio.create_task(
                c.post("/v1/audio/transcriptions", headers=headers | auth(), content=held_body())
            )
            await asyncio.wait_for(reading.wait(), 1)
            other_headers = headers.copy()
            if key:
                other_headers |= auth(GOOD_KEY if key == "same" else SCRIBE_KEY)
            try:
                response = await c.post(
                    "/v1/audio/transcriptions", headers=other_headers, content=rejected_body()
                )
                assert response.status_code == code
                if key:
                    error = "too_many_requests" if key == "same" else "audio_intake_busy"
                    assert response.json()["error"]["code"] == error
            finally:
                finish.set()
                await first

    asyncio.run(go())
    assert not any(app.state.gateway.slots.busy.values())


@pytest.mark.parametrize("oversized", [False, True])
def test_audio_form_closes_files_on_invalid_fields_and_chunked_overflow(
    settings, registry, ledger, monkeypatch, oversized
):
    """Close spooled files on validation failure and at a receive-time 413.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        oversized: Whether the request exceeds the configured byte limit.
    """
    from starlette import formparsers

    from hailiq.main import AUDIO_FORM_OVERHEAD

    settings.hailiq_max_audio_bytes = 1000
    app = create_app(settings, registry, CATALOG, ledger)
    opened = []
    create_file = formparsers.SpooledTemporaryFile

    def track_file(*args, **kwargs):
        """Keep track of the temporary files created by the multipart parser.

        Args:
            *args: Positional arguments forwarded by the test double.
            **kwargs: Keyword arguments supplied by the operation under test.

        Returns:
            The temporary file created by the multipart parser.
        """
        file = create_file(*args, **kwargs)
        opened.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_file)

    async def go():
        """Send an invalid form, optionally crossing the multipart wire limit mid-file.

        Returns:
            The gateway response when the uploaded form fails parsing or validation.
        """
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            file_size = AUDIO_FORM_OVERHEAD + 2000 if oversized else 64
            request = c.build_request(
                "POST",
                "/v1/audio/transcriptions",
                data={"unsupported": "fixture"},
                files={"file": ("input.wav", b"x" * file_size)},
            )
            payload = request.read()

            async def body():
                """Send headers in an initial chunk so a spool exists before overflow.

                Yields:
                    Multipart form bytes in two chunks.
                """
                yield payload[:512]
                yield payload[512:]

            headers = {"Content-Type": request.headers["Content-Type"]} | auth()
            return await c.post("/v1/audio/transcriptions", headers=headers, content=body())

    response = asyncio.run(go())
    assert response.status_code == (413 if oversized else 400)
    if oversized:
        assert response.json()["error"]["code"] == "audio_too_large"
    assert len(opened) == 1 and opened[0].closed
    assert not any(app.state.gateway.slots.busy.values())


@pytest.mark.parametrize("started", [False, True])
def test_unexpected_errors_are_redacted_at_uvicorn_boundary(client, caplog, started):
    """Drive Uvicorn's actual ASGI cycle and inspect both the wire and server log.

    Args:
        client: In-process HTTP client for the fixture gateway.
        caplog: Pytest capture fixture for gateway and server log records.
        started: Whether the failure occurs after the response has started.
    """
    import logging
    from unittest.mock import Mock

    import h11
    from fastapi.responses import StreamingResponse
    from uvicorn.protocols.http.flow_control import FlowControl
    from uvicorn.protocols.http.h11_impl import RequestResponseCycle

    canary = "synthetic-diagnostic-" + str(78943)
    app = client.app

    @app.get("/boundary/{marker}")
    async def boundary(marker: str):
        """Fail with a synthetic diagnostic before or after the headers are sent.

        Args:
            marker: Synthetic diagnostic marker passed in the route path.

        Returns:
            A streaming HTTP response if headers are sent before the exception.

        Raises:
            ValueError: Synthetic failure before starting a response.
        """

        async def body():
            """Send one frame, then raise an unexpected exception.

            Yields:
                The first stream frame.

            Raises:
                ValueError: Synthetic exception raised after sending the first frame.
            """
            yield b"first"
            raise ValueError(marker)

        if started:
            return StreamingResponse(body())
        raise ValueError(marker)

    async def go():
        """Pass a synthetic request through Uvicorn without opening a socket.

        Returns:
            The complete HTTP wire bytes recorded from Uvicorn's test transport.
        """
        conn = h11.Connection(h11.SERVER)
        conn.receive_data(b"GET /boundary HTTP/1.1\r\nHost: fixture\r\n\r\n")
        conn.next_event()
        conn.next_event()
        transport = Mock()
        transport.is_closing.return_value = False
        cycle = RequestResponseCycle(
            scope={
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": f"/boundary/{canary}",
                "root_path": "",
                "headers": [],
                "query_string": b"",
                "server": ("fixture", 80),
                "client": ("fixture", 1234),
            },
            conn=conn,
            transport=transport,
            flow=FlowControl(transport),
            logger=logging.getLogger("uvicorn.error"),
            access_logger=logging.getLogger("uvicorn.access"),
            access_log=False,
            default_headers=[],
            message_event=asyncio.Event(),
            on_response=Mock(),
        )
        cycle.more_body = False
        await cycle.run_asgi(app)
        return b"".join(call.args[0] for call in transport.write.call_args_list)

    wire = asyncio.run(go())
    assert canary.encode() not in wire and canary not in caplog.text
    if started:
        assert b"200 OK" in wire and "HTTP response interrupted" in caplog.text
    else:
        assert b"500 Internal Server Error" in wire and b"internal_error" in wire
        assert "Exception in ASGI application" not in caplog.text
