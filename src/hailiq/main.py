"""HailIQ FastAPI app."""

import asyncio
import contextlib
import logging
import signal
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__, router
from .apps import MODES, PRIVACY_LEVELS, App, AppRegistry
from .auth import require_admin, require_app
from .catalog import Catalog, load_catalog
from .config import Settings, get_settings
from .cooldown import Cooldowns
from .db import Ledger, month_start_iso, now_iso, parse_since
from .errors import GatewayError, install_handlers
from .schemas import ChatCompletionRequest

log = logging.getLogger("hailiq")


def create_app(
    settings: Settings | None = None,
    registry: AppRegistry | None = None,
    catalog: Catalog | None = None,
    ledger: Ledger | None = None,
    cooldowns: Cooldowns | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    # Fail fast at startup if the config is broken.
    catalog = catalog or load_catalog(settings.models_file)
    registry = registry if registry is not None else AppRegistry.from_file(settings.apps_file)

    def reload() -> bool:
        """Re-read models.yaml and apps.yaml. On any error, keep the running config."""
        try:
            new_catalog = load_catalog(settings.models_file)
            new_registry = AppRegistry.from_file(settings.apps_file)
        except Exception:
            log.exception("Config reload failed; keeping the current config")
            return False
        app.state.gateway.catalog = new_catalog
        app.state.registry = new_registry
        log.info(
            "Config reloaded: %d aliases, %d apps", len(new_catalog.aliases), len(new_registry)
        )
        return True

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        loop = asyncio.get_running_loop()
        hup = False
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(signal.SIGHUP, reload)
            hup = True
        yield
        if hup:
            loop.remove_signal_handler(signal.SIGHUP)

    app = FastAPI(
        title="HailIQ", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.reload = reload
    app.state.gateway = router.Gateway(
        settings=settings,
        catalog=catalog,
        ledger=ledger or Ledger(settings.hailiq_db_path),
        cooldowns=cooldowns or Cooldowns(),
    )
    install_handlers(app)

    @app.get("/health")
    async def health():
        """No key needed, so it says nothing about apps, models or spend: only counts."""
        gw: router.Gateway = app.state.gateway
        db_ok = await gw.ledger.writable()
        active = gw.cooldowns.active()
        body = {
            "status": "ok" if db_ok else "degraded",
            "version": __version__,
            "db": "ok" if db_ok else "not_writable",
            "cooldowns": {
                "models": sum(k.startswith("model:") for k in active),
                "providers": sum(k.startswith("provider:") for k in active),
            },
        }
        # 503 makes Docker's healthcheck (and the alert job) notice a log that can't be written.
        return JSONResponse(body, status_code=200 if db_ok else 503)

    @app.get("/usage")
    async def usage(_: Annotated[None, Depends(require_admin)], since: str | None = None):
        gw: router.Gateway = app.state.gateway
        start = parse_since(since) if since else month_start_iso()
        month_spend = await gw.ledger.month_spend()
        cap = gw.catalog.monthly_paid_cap_usd
        return {
            "object": "usage",
            "since": start,
            "until": now_iso(),
            **(await gw.ledger.usage(start)),
            "month": {
                "since": month_start_iso(),
                "spend_usd": round(month_spend, 6),
                "cap_usd": cap,
                "percent_of_cap": round(100 * month_spend / cap, 1) if cap else None,
            },
        }

    @app.get("/v1/models")
    async def list_models(_: Annotated[App, Depends(require_app)]):
        gw: router.Gateway = app.state.gateway
        return {
            "object": "list",
            "data": [
                {
                    "id": alias,
                    "object": "model",
                    "owned_by": "hailiq",
                    "models": [
                        {"model": e.model, "tier": e.tier, "data": e.data, "tools": e.tools}
                        for e in entries
                    ],
                }
                for alias, entries in gw.catalog.aliases.items()
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        job = router.Job(
            app=caller,
            alias=body.model,
            mode=body.mode or _header(request, "x-hailiq-mode", MODES) or caller.default_mode,
            privacy=body.privacy
            or _header(request, "x-hailiq-privacy", PRIVACY_LEVELS)
            or caller.default_privacy,
            messages=body.messages,
            params=body.provider_params(),
            stream=body.stream,
        )
        return await router.run(app.state.gateway, job)

    return app


def _header(request: Request, name: str, allowed: tuple[str, ...]) -> str | None:
    value = request.headers.get(name)
    if value is None:
        return None
    value = value.strip().lower()
    if value not in allowed:
        raise GatewayError(
            400,
            f"{name} must be one of: {', '.join(allowed)}.",
            "invalid_request_error",
            "invalid_header",
        )
    return value


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    return create_app()
