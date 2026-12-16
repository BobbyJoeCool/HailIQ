"""Admin dashboard: login, sessions, CSRF, audit log. Pages live under /admin.

Reachable only where HailIQ is (Tailscale). Sign-in uses HAILIQ_ADMIN_KEY from .env; with no
admin key set, the dashboard is off. Sessions live in memory, so a restart signs everyone out.

Never shown, logged or stored: the admin key, the session token, provider keys, app keys.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qsl, urlsplit

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import __version__
from . import keys as appkeys
from .apps import MODES, PRIVACY_LEVELS, AppRegistry
from .balances import BalanceBook, balances_report
from .config import PROVIDER_KEY_FIELDS
from .cooldown import provider_key
from .db import now_iso
from .keycheck import check_key
from .keystore import KeyStoreError, clean_key
from .usage import usage_report

log = logging.getLogger("hailiq.admin")

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")

COOKIE = "hailiq_admin"
SESSION_MAX_SECONDS = 8 * 3600
SESSION_IDLE_SECONDS = 3600
MAX_SESSIONS = 20
FORM_MAX_BYTES = 16 * 1024
FORM_MAX_FIELDS = 32

# Login throttling: per client, and for the whole gateway.
FAIL_WINDOW_SECONDS = 15 * 60
FAILS_PER_CLIENT = 5
FAILS_TOTAL = 20

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'self'; img-src 'self'; script-src 'none'; "
        "connect-src 'self'; manifest-src 'self'; form-action 'self'; frame-ancestors 'none'; "
        "base-uri 'none'"
    ),
    "Cache-Control": "no-store",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    # Not no-referrer: with that, browsers send "Origin: null" on form posts.
    "Referrer-Policy": "same-origin",
}


# --- sessions and throttling -------------------------------------------------


@dataclass
class Session:
    csrf: str
    created: float
    seen: float


@dataclass
class Sessions:
    clock: Any = time.monotonic
    _by_hash: dict[str, Session] = field(default_factory=dict)

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def create(self) -> tuple[str, Session]:
        now = self.clock()
        self._expire(now)
        while len(self._by_hash) >= MAX_SESSIONS:  # drop the oldest
            oldest = min(self._by_hash, key=lambda h: self._by_hash[h].created)
            del self._by_hash[oldest]
        token = secrets.token_urlsafe(32)
        session = Session(csrf=secrets.token_urlsafe(32), created=now, seen=now)
        self._by_hash[self._hash(token)] = session
        return token, session

    def get(self, token: str | None) -> Session | None:
        if not token or len(token) > 128:
            return None
        now = self.clock()
        self._expire(now)
        session = self._by_hash.get(self._hash(token))
        if session is not None:
            session.seen = now
        return session

    def drop(self, token: str | None) -> None:
        if token:
            self._by_hash.pop(self._hash(token), None)

    def _expire(self, now: float) -> None:
        for h, s in list(self._by_hash.items()):
            if now - s.created > SESSION_MAX_SECONDS or now - s.seen > SESSION_IDLE_SECONDS:
                del self._by_hash[h]

    def __len__(self) -> int:
        return len(self._by_hash)


@dataclass
class Throttle:
    clock: Any = time.monotonic
    _fails: deque = field(default_factory=deque)  # (time, client)

    def _trim(self, now: float) -> None:
        while self._fails and now - self._fails[0][0] > FAIL_WINDOW_SECONDS:
            self._fails.popleft()

    def blocked(self, client: str) -> bool:
        now = self.clock()
        self._trim(now)
        mine = sum(1 for _, c in self._fails if c == client)
        return mine >= FAILS_PER_CLIENT or len(self._fails) >= FAILS_TOTAL

    def fail(self, client: str) -> None:
        self._fails.append((self.clock(), client))

    def clear(self, client: str) -> None:
        self._fails = deque((t, c) for t, c in self._fails if c != client)


# --- request helpers --------------------------------------------------------


class LoginRequired(Exception):
    pass


class FormError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def client_of(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def read_form(request: Request) -> dict[str, str]:
    """Parse a small urlencoded form (no python-multipart). Duplicate fields are refused."""
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/x-www-form-urlencoded":
        raise FormError(415, "Forms must be sent as application/x-www-form-urlencoded.")
    body = await request.body()
    if len(body) > FORM_MAX_BYTES:
        raise FormError(413, "Form too large.")
    try:
        pairs = parse_qsl(
            body.decode("utf-8"),
            keep_blank_values=True,
            strict_parsing=False,
            max_num_fields=FORM_MAX_FIELDS,
        )
    except (UnicodeDecodeError, ValueError):
        raise FormError(400, "Form can't be read.") from None
    form: dict[str, str] = {}
    for name, value in pairs:
        if name in form:
            raise FormError(400, "Form has a repeated field.")
        form[name] = value
    return form


def same_origin(request: Request) -> bool:
    """A POST must come from a page on this host: Origin (or Referer) must match Host."""
    host = request.headers.get("host", "").lower()
    source = request.headers.get("origin") or request.headers.get("referer")
    if not host or not source or source == "null":
        return False
    parts = urlsplit(source)
    return parts.scheme in ("http", "https") and parts.netloc.lower() == host


def current_session(request: Request) -> Session:
    session = request.app.state.admin_sessions.get(request.cookies.get(COOKIE))
    if session is None:
        raise LoginRequired
    return session


async def checked_form(
    request: Request, session: Annotated[Session, Depends(current_session)]
) -> dict[str, str]:
    """For every signed-in POST: same origin, then the session's CSRF token."""
    if not same_origin(request):
        raise FormError(403, "This form must be sent from the dashboard itself.")
    form = await read_form(request)
    if not hmac.compare_digest(form.get("csrf", "").encode(), session.csrf.encode()):
        raise FormError(403, "The page was out of date. Reload it and try again.")
    return form


async def audit(request: Request, action: str, outcome: str, target: str | None = None) -> None:
    await request.app.state.gateway.ledger.audit(action, outcome, target, client_of(request))


def render(
    request: Request, name: str, context: dict[str, Any] | None = None, status: int = 200
) -> HTMLResponse:
    ctx = {"version": __version__, **(context or {})}
    return templates.TemplateResponse(request, name, ctx, status_code=status)


def _admin_key(request: Request) -> bytes | None:
    key = request.app.state.settings.hailiq_admin_key
    return key.get_secret_value().strip().encode() if key else None


# --- routes ------------------------------------------------------------------

router = APIRouter(prefix="/admin", include_in_schema=False)


# Lets "Add to Home Screen" (iPhone) and "Add to Dock" (Mac Safari) open the dashboard in its
# own window with the HailIQ icon. Public: browsers fetch it without cookies.
MANIFEST = {
    "name": "HailIQ",
    "short_name": "HailIQ",
    "description": "HailIQ gateway admin: provider keys, apps and usage",
    "start_url": "/admin",
    "scope": "/admin",
    "display": "standalone",
    "background_color": "#000b28",
    "theme_color": "#000b28",
    "icons": [
        {"src": "/admin/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/admin/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
    ],
}


@router.get("/manifest.webmanifest")
async def manifest():
    return JSONResponse(MANIFEST, media_type="application/manifest+json")


@router.get("/login")
async def login_page(request: Request):
    if _admin_key(request) is None:
        return render(request, "admin/off.html", status=503)
    if request.app.state.admin_sessions.get(request.cookies.get(COOKIE)):
        return RedirectResponse("/admin", status_code=303)
    return render(request, "admin/login.html")


@router.post("/login")
async def login(request: Request):
    expected = _admin_key(request)
    if expected is None:
        return render(request, "admin/off.html", status=503)
    client = client_of(request)
    throttle: Throttle = request.app.state.admin_throttle
    if not same_origin(request):
        raise FormError(403, "Sign in from the dashboard's own login page.")
    if throttle.blocked(client):
        # Not audited: the failures that caused the lockout already are, and a client
        # hammering a locked door shouldn't be able to grow the audit table.
        msg = "Too many failed sign-ins. Wait 15 minutes and try again."
        return render(request, "admin/login.html", {"error": msg}, status=429)
    form = await read_form(request)
    given = form.get("admin_key", "").strip().encode()
    if not given or not hmac.compare_digest(given, expected):
        throttle.fail(client)
        await audit(request, "login", "failed")
        log.warning("Admin sign-in failed from %s", client)
        return render(request, "admin/login.html", {"error": "Wrong admin key."}, status=401)
    throttle.clear(client)
    token, _ = request.app.state.admin_sessions.create()
    await audit(request, "login", "ok")
    log.info("Admin signed in from %s", client)
    response = RedirectResponse("/admin", status_code=303)
    response.set_cookie(
        COOKIE,
        token,
        max_age=SESSION_MAX_SECONDS,
        path="/admin",
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    return response


@router.post("/logout")
async def logout(request: Request, _: Annotated[dict, Depends(checked_form)]):
    request.app.state.admin_sessions.drop(request.cookies.get(COOKIE))
    await audit(request, "logout", "ok")
    response = RedirectResponse("/admin/login", status_code=303)
    response.delete_cookie(COOKIE, path="/admin")
    return response


@router.get("")
async def home(request: Request, session: Annotated[Session, Depends(current_session)]):
    state = request.app.state
    gw = state.gateway
    keys = state.settings.keystore.status() if state.settings.keystore else []
    return render(
        request,
        "admin/home.html",
        {
            "csrf": session.csrf,
            "page": "home",
            "apps_enabled": state.registry.enabled_count(),
            "apps_total": len(state.registry),
            "aliases": len(gw.catalog.aliases),
            "keys_set": sum(k.is_set for k in keys),
            "keys_total": len(keys),
            "audit": await gw.ledger.recent_audit(25),
        },
    )


# --- provider keys -------------------------------------------------------------

KEY_NOTICES = {
    "saved": "The provider accepted the new {provider} key. It's saved and in use now.",
    "removed": "The {provider} key is removed. Models from {provider} are skipped until a key "
    "is set again.",
}


def _known_provider(provider: str) -> str:
    if provider not in PROVIDER_KEY_FIELDS:
        raise FormError(404, "HailIQ doesn't know that provider.")
    return provider


async def keys_page(
    request: Request,
    session: Session,
    *,
    notice: str | None = None,
    error: str | None = None,
    error_provider: str | None = None,
    status: int = 200,
):
    state = request.app.state
    gw = state.gateway
    active = gw.cooldowns.active()
    used_by: dict[str, list[str]] = {p: [] for p in PROVIDER_KEY_FIELDS}
    for alias, entries in gw.catalog.all_aliases().items():
        for provider in dict.fromkeys(e.provider for e in entries):
            used_by.setdefault(provider, []).append(alias)
    rows = [
        {
            "provider": k.provider,
            "is_set": k.is_set,
            "last4": k.last4,
            "changed_at": k.changed_at,
            "aliases": used_by.get(k.provider, []),
            "cooling": active.get(provider_key(k.provider)),
        }
        for k in state.settings.keystore.status()
    ]
    return render(
        request,
        "admin/keys.html",
        {
            "csrf": session.csrf,
            "page": "keys",
            "rows": rows,
            "notice": notice,
            "error": error,
            "error_provider": error_provider,
        },
        status=status,
    )


@router.get("/keys")
async def keys(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    done: str | None = None,
    provider: str | None = None,
):
    notice = None
    if done in KEY_NOTICES and provider in PROVIDER_KEY_FIELDS:
        notice = KEY_NOTICES[done].format(provider=provider)
    return await keys_page(request, session, notice=notice)


@router.post("/keys/{provider}")
async def set_key(
    request: Request,
    provider: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    provider = _known_provider(provider)
    try:
        value = clean_key(provider, form.get("key", ""))
    except KeyStoreError as exc:
        await audit(request, "key_set", "invalid", provider)
        return await keys_page(
            request, session, error=str(exc), error_provider=provider, status=400
        )
    gw = request.app.state.gateway
    model = next((e.model for e in gw.catalog.models() if e.provider == provider), None)
    async with request.app.state.admin_http() as client:
        result = await check_key(provider, value, client, model)
    if not result.ok:
        await audit(request, "key_set", result.outcome, provider)
        log.warning(
            "Key for %s not saved: test call %s (%s)", provider, result.outcome, result.detail
        )
        return await keys_page(
            request, session, error=result.message, error_provider=provider, status=422
        )
    try:
        request.app.state.settings.keystore.set(provider, value)
    except OSError as exc:
        await audit(request, "key_set", "write_failed", provider)
        log.error("Key for %s not saved: %s", provider, type(exc).__name__)
        return await keys_page(
            request,
            session,
            error="The key was accepted but couldn't be written to disk. Nothing changed.",
            error_provider=provider,
            status=500,
        )
    gw.cooldowns.clear(provider_key(provider))  # an auth cooldown was about the old key
    request.app.state.balances.forget(provider)  # the balance belonged to the old key
    await audit(request, "key_set", "ok", provider)
    log.info("Key for %s replaced from the dashboard", provider)
    return RedirectResponse(f"/admin/keys?done=saved&provider={provider}", status_code=303)


@router.post("/keys/{provider}/remove")
async def remove_key(
    request: Request,
    provider: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    provider = _known_provider(provider)
    if form.get("confirm") != provider:
        return await keys_page(
            request,
            session,
            error=f"Type {provider} in the box to confirm removing its key.",
            error_provider=provider,
            status=400,
        )
    try:
        removed = request.app.state.settings.keystore.remove(provider)
    except OSError as exc:
        await audit(request, "key_remove", "write_failed", provider)
        log.error("Key for %s not removed: %s", provider, type(exc).__name__)
        return await keys_page(
            request,
            session,
            error="Couldn't write the change to disk. Nothing changed.",
            error_provider=provider,
            status=500,
        )
    request.app.state.balances.forget(provider)
    await audit(request, "key_remove", "ok" if removed else "not_set", provider)
    if removed:
        log.info("Key for %s removed from the dashboard", provider)
    return RedirectResponse(f"/admin/keys?done=removed&provider={provider}", status_code=303)


# --- apps ----------------------------------------------------------------------------

APP_NOTICES = {"saved": "Settings for {app} saved and in use."}


def _app_settings(form: dict[str, str]) -> dict[str, Any]:
    """Read an app's settings from a form. Every field must be present and valid."""
    choices = {
        "enabled": {"on": True, "off": False},
        "paid_allowed": {"yes": True, "no": False},
        "default_mode": {m: m for m in MODES},
        "default_privacy": {p: p for p in PRIVACY_LEVELS},
        "min_privacy": {"none": None, "no-train": "no-train"},
    }
    out = {}
    for name, allowed in choices.items():
        value = form.get(name)
        if value not in allowed:
            raise FormError(400, f"Choose a value for {name.replace('_', ' ')}.")
        out[name] = allowed[value]
    return out


def _reload_registry(request: Request) -> None:
    path = request.app.state.settings.apps_file
    request.app.state.registry = AppRegistry.from_file(path, reload=True)


async def apps_page(
    request: Request,
    session: Session,
    *,
    notice: str | None = None,
    error: str | None = None,
    new_key: dict | None = None,
    status: int = 200,
):
    registry: AppRegistry = request.app.state.registry
    seen = await request.app.state.gateway.ledger.last_seen()
    rows = [{"app": a, "last_seen": seen.get(a.name)} for a in registry.apps()]
    return render(
        request,
        "admin/apps.html",
        {
            "csrf": session.csrf,
            "page": "apps",
            "rows": rows,
            "modes": MODES,
            "privacy_levels": PRIVACY_LEVELS,
            "notice": notice,
            "error": error,
            "new_key": new_key,
        },
        status=status,
    )


@router.get("/apps")
async def apps(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    done: str | None = None,
    app: str | None = None,
):
    notice = None
    registry: AppRegistry = request.app.state.registry
    if done in APP_NOTICES and app and registry.get(app):
        notice = APP_NOTICES[done].format(app=app)
    return await apps_page(request, session, notice=notice)


async def _write_apps(request: Request, session: Session, action: str, target: str, write):
    """Run an apps.yaml write; on a refusal, show why and change nothing."""
    try:
        result = write()
        _reload_registry(request)
    except ValueError as exc:  # includes RegistryError: names and settings only, no keys
        await audit(request, action, "refused", target)
        return None, await apps_page(request, session, error=str(exc), status=400)
    except OSError as exc:
        await audit(request, action, "write_failed", target)
        log.error("apps.yaml not written (%s): %s", action, type(exc).__name__)
        return None, await apps_page(
            request, session, error="Couldn't write apps.yaml. Nothing changed.", status=500
        )
    await audit(request, action, "ok", target)
    return result, None


@router.post("/apps")
async def add_app(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    name = form.get("name", "").strip()
    settings = _app_settings(form)
    path = request.app.state.settings.apps_file
    key, failed = await _write_apps(
        request,
        session,
        "app_add",
        name if appkeys.NAME.match(name) else "(invalid name)",
        lambda: appkeys.add_app(path, appkeys.check_name(name), settings=settings),
    )
    if failed:
        return failed
    log.info("App %s added from the dashboard", name)
    return await apps_page(request, session, new_key={"app": name, "key": key, "added": True})


@router.post("/apps/{name}")
async def edit_app(
    request: Request,
    name: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    if request.app.state.registry.get(name) is None:
        raise FormError(404, "No app by that name.")
    settings = _app_settings(form)
    path = request.app.state.settings.apps_file
    _, failed = await _write_apps(
        request, session, "app_edit", name, lambda: appkeys.edit_app(path, name, settings)
    )
    if failed:
        return failed
    log.info("App %s settings changed from the dashboard", name)
    return RedirectResponse(f"/admin/apps?done=saved&app={name}", status_code=303)


@router.post("/apps/{name}/rotate")
async def rotate_app(
    request: Request,
    name: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    if request.app.state.registry.get(name) is None:
        raise FormError(404, "No app by that name.")
    if form.get("confirm") != name:
        return await apps_page(
            request, session, error=f"Type {name} in the box to confirm a new key.", status=400
        )
    path = request.app.state.settings.apps_file
    key, failed = await _write_apps(
        request, session, "app_rotate", name, lambda: appkeys.add_app(path, name, rotate=True)
    )
    if failed:
        return failed
    log.info("App %s key rotated from the dashboard", name)
    return await apps_page(request, session, new_key={"app": name, "key": key, "added": False})


# --- usage -------------------------------------------------------------------------

RANGES = {
    "month": "This month",
    "7d": "Last 7 days",
    "24h": "Last 24 hours",
    "today": "Today (UTC)",
}


def _range_start(name: str, now: datetime) -> str | None:
    if name == "7d":
        return now_iso(now - timedelta(days=7))
    if name == "24h":
        return now_iso(now - timedelta(hours=24))
    if name == "today":
        return now.strftime("%Y-%m-%dT00:00:00Z")
    return None  # this month


@router.get("/usage")
async def usage(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    range: str = "month",  # noqa: A002 - the query parameter's name
):
    if range not in RANGES:
        range = "month"
    gw = request.app.state.gateway
    now = datetime.now(UTC)
    report = await usage_report(gw, _range_start(range, now), now)
    tiers = {e.model: e.tier for e in gw.catalog.models()}
    served = sum(r["requests"] for r in report["by_model"])
    free = sum(r["requests"] for r in report["by_model"] if tiers.get(r["model"]) == "free")
    totals = report["totals"]
    month = report["month"]
    pct = month["percent_of_cap"]
    if pct is None:
        cap_state = None
    elif pct >= 100:
        cap_state = ("critical", "Cap reached: paid calls get 402 until next month")
    elif pct >= 80:
        cap_state = ("warning", "Over 80% of the cap")
    else:
        cap_state = ("good", "Under the cap")
    for row in report["by_model"]:
        row["tier"] = tiers.get(row["model"], "not in models.yaml")
    return render(
        request,
        "admin/usage.html",
        {
            "csrf": session.csrf,
            "page": "usage",
            "ranges": RANGES,
            "range": range,
            "r": report,
            "success_pct": round(100 * totals["ok"] / totals["requests"], 1)
            if totals["requests"]
            else None,
            "free_pct": round(100 * free / served, 1) if served else None,
            "meter_pct": min(pct or 0, 100),
            "cap_state": cap_state,
        },
    )


# --- balances ----------------------------------------------------------------------


@router.get("/balances")
async def balances(request: Request, session: Annotated[Session, Depends(current_session)]):
    state = request.app.state
    async with state.admin_http() as client:
        report = await balances_report(state.gateway, state.settings, state.balances, client)
    return render(
        request,
        "admin/balances.html",
        {
            "csrf": session.csrf,
            "page": "balances",
            "rows": report["data"],
            "untraced": report["untraced_spend_usd"],
        },
    )


@router.post("/balances/refresh")
async def refresh_balances(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    _: Annotated[dict, Depends(checked_form)],
):
    request.app.state.balances.forget()
    return RedirectResponse("/admin/balances", status_code=303)


def install(app: FastAPI) -> None:
    app.state.admin_sessions = Sessions()
    app.state.admin_throttle = Throttle()
    # The HTTP client for key test calls and balance checks; tests swap in a mock transport.
    app.state.admin_http = lambda: httpx.AsyncClient(follow_redirects=False)
    app.state.balances = BalanceBook()
    app.include_router(router)
    app.mount("/admin/static", StaticFiles(directory=HERE / "static"), name="admin-static")

    @app.exception_handler(LoginRequired)
    async def _login_required(request: Request, _: LoginRequired):
        response = RedirectResponse("/admin/login", status_code=303)
        response.delete_cookie(COOKIE, path="/admin")
        return response

    @app.exception_handler(FormError)
    async def _form_error(request: Request, exc: FormError):
        return render(request, "admin/error.html", {"message": exc.message}, status=exc.status)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        if request.url.path == "/admin" or request.url.path.startswith("/admin/"):
            for name, value in SECURITY_HEADERS.items():
                response.headers.setdefault(name, value)
        return response
