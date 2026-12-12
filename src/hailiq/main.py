"""HailIQ FastAPI app."""

import logging
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__, providers
from .apps import App, AppRegistry
from .auth import require_app
from .config import Settings, get_settings
from .errors import GatewayError, install_handlers
from .schemas import ChatCompletionRequest

log = logging.getLogger("hailiq")


def create_app(settings: Settings | None = None, registry: AppRegistry | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="HailIQ", version=__version__, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.registry = (
        registry if registry is not None else AppRegistry.from_file(settings.apps_file)
    )
    install_handlers(app)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        if body.stream:
            raise GatewayError(
                400,
                "Streaming is not supported yet. Send the request with stream=false.",
                "invalid_request_error",
                "stream_not_supported",
            )
        key = settings.openrouter_api_key
        if key is None or not key.get_secret_value():
            raise GatewayError(
                503, "No provider is configured on the gateway.", "api_error", "no_provider"
            )

        # Phase 1: every alias goes to the one configured model.
        model = settings.hailiq_phase1_model
        result = await providers.chat(
            model=model,
            messages=body.messages,
            params=body.provider_params(),
            api_key=key.get_secret_value(),
            timeout_s=settings.hailiq_request_timeout,
        )
        log.info("app=%s alias=%s model=%s ok", caller.name, body.model, model)
        result["model"] = model
        return JSONResponse(
            result,
            headers={
                "X-HailIQ-Model": model,
                "X-HailIQ-Provider": providers.provider_of(model),
                "X-HailIQ-Attempts": "1",
            },
        )

    return app


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app()
