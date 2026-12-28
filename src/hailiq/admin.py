"""Admin dashboard: login, sessions, CSRF, audit log. Pages live under /admin.

Reachable only where HailIQ is (Tailscale). Sign-in uses HAILIQ_ADMIN_KEY from .env; with no
admin key set, the dashboard is off. Sessions live in memory, so a restart signs everyone out.

Never shown, logged or stored: the admin key, the session token, provider keys, app keys.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qsl, urlsplit

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from . import keys as appkeys
from .apps import MODES, PRIVACY_LEVELS, AppRegistry
from .balances import BalanceBook, balances_report
from .billing import free_routes, verification_issues, voices_route
from .catalog import secret_provider
from .config import KEY_DETAILS, KEY_SLOTS
from .cooldown import provider_key
from .db import now_iso
from .keycheck import check_key
from .keystore import KeyStoreError, clean_detail, clean_key, clean_limit
from .modelcheck import ModelCheck
from .reports import latest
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
    """Store the CSRF token and monotonic creation and activity times for one admin session.

    Attributes:
        csrf: Token checked on authenticated admin form submissions.
        created: Monotonic time when the session began.
        seen: Monotonic time of the last authenticated request.
    """

    csrf: str
    created: float
    seen: float


@dataclass
class Sessions:
    """Manage hashed session tokens, idle expiry, and the maximum number of admin sessions.

    Attributes:
        clock: Clock used for creation and expiration.
    """

    clock: Any = time.monotonic
    _by_hash: dict[str, Session] = field(default_factory=dict)

    @staticmethod
    def _hash(token: str) -> str:
        """Hash a session token for in-memory lookup.

        Args:
            token: Raw admin session token.

        Returns:
            The token's SHA-256 hex digest.
        """
        return hashlib.sha256(token.encode()).hexdigest()

    def create(self) -> tuple[str, Session]:
        """Create a session and evict the oldest ones if the store is full.

        Returns:
            The raw cookie token and its in-memory session.
        """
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
        """Look up a valid session, expire stale sessions, and refresh the session's activity time.

        Args:
            token: Raw token from the admin cookie.

        Returns:
            The matching active session or None.
        """
        if not token or len(token) > 128:
            return None
        now = self.clock()
        self._expire(now)
        session = self._by_hash.get(self._hash(token))
        if session is not None:
            session.seen = now
        return session

    def drop(self, token: str | None) -> None:
        """Remove the session associated with a cookie token.

        Args:
            token: Raw token from the admin cookie.
        """
        if token:
            self._by_hash.pop(self._hash(token), None)

    def _expire(self, now: float) -> None:
        """Remove sessions that exceeded their total or idle lifetime.

        Args:
            now: Current monotonic time in seconds.
        """
        for h, s in list(self._by_hash.items()):
            if now - s.created > SESSION_MAX_SECONDS or now - s.seen > SESSION_IDLE_SECONDS:
                del self._by_hash[h]

    def __len__(self) -> int:
        """Count the entries currently stored in the session table.

        Returns:
            The number of stored sessions before further expiry.
        """
        return len(self._by_hash)


@dataclass
class Throttle:
    """Track recent sign-in failures per client address and across the dashboard.

    Attributes:
        clock: Clock used for calculating the sign-in failure window.
    """

    clock: Any = time.monotonic
    _fails: deque = field(default_factory=deque)  # (time, client)

    def _trim(self, now: float) -> None:
        """Discard sign-in failures outside the rolling throttle window.

        Args:
            now: Current monotonic time in seconds.
        """
        while self._fails and now - self._fails[0][0] > FAIL_WINDOW_SECONDS:
            self._fails.popleft()

    def blocked(self, client: str) -> bool:
        """Prune stale failures and check both dashboard throttling limits.

        Args:
            client: Address of the client attempting to sign in.

        Returns:
            Whether this client is blocked by its own or the global limit.
        """
        now = self.clock()
        self._trim(now)
        mine = sum(1 for _, c in self._fails if c == client)
        return mine >= FAILS_PER_CLIENT or len(self._fails) >= FAILS_TOTAL

    def fail(self, client: str) -> None:
        """Add one sign-in failure to the throttle window.

        Args:
            client: Address of the client that failed to sign in.
        """
        self._fails.append((self.clock(), client))

    def clear(self, client: str) -> None:
        """Remove past sign-in failures for the client after a successful login.

        Args:
            client: Address of the authenticated client.
        """
        self._fails = deque((t, c) for t, c in self._fails if c != client)


# --- request helpers --------------------------------------------------------


class LoginRequired(Exception):
    """Signal that an admin request needs to redirect to the login page."""

    pass


class FormError(Exception):
    """Carry the public status and message for a rejected dashboard form."""

    def __init__(self, status: int, message: str):
        """Record a safe dashboard form error.

        Args:
            status: HTTP status to return
            message: Public explanation of the rejection.
        """
        super().__init__(message)
        self.status = status
        self.message = message


def client_of(request: Request) -> str:
    """Read the peer address from the ASGI request.

    Args:
        request: Incoming ASGI request.

    Returns:
        A client address or the fallback label when no peer is available.
    """
    return request.client.host if request.client else "unknown"


async def read_form(request: Request) -> dict[str, str]:
    """Read and validate a small URL-encoded dashboard form.

    Args:
        request: Incoming ASGI request.

    Returns:
        The unique form fields and their decoded values.

    Raises:
        FormError: The form type, size, encoding or fields are invalid.
    """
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
    """Check the Origin or Referer against the dashboard Host header.

    Args:
        request: Dashboard request with Host and Origin or Referer headers.

    Returns:
        Whether the request came from an HTTP or HTTPS origin on the same host.

    Raises:
        ValueError: The origin URL is malformed.
    """
    host = request.headers.get("host", "").lower()
    source = request.headers.get("origin") or request.headers.get("referer")
    if not host or not source or source == "null":
        return False
    parts = urlsplit(source)
    return parts.scheme in ("http", "https") and parts.netloc.lower() == host


def current_session(request: Request) -> Session:
    """Resolve the dashboard's cookie and refresh its session activity.

    Args:
        request: Incoming ASGI request.

    Returns:
        The authenticated admin session.

    Raises:
        LoginRequired: The cookie is absent, invalid or expired.
    """
    session = request.app.state.admin_sessions.get(request.cookies.get(COOKIE))
    if session is None:
        raise LoginRequired
    return session


async def checked_form(
    request: Request, session: Annotated[Session, Depends(current_session)]
) -> dict[str, str]:
    """Check the origin and CSRF token before applying any signed-in form action.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.

    Returns:
        The decoded and verified form fields.

    Raises:
        FormError: The origin, form data or CSRF token is invalid.
    """
    if not same_origin(request):
        raise FormError(403, "This form must be sent from the dashboard itself.")
    form = await read_form(request)
    if not hmac.compare_digest(form.get("csrf", "").encode(), session.csrf.encode()):
        raise FormError(403, "The page was out of date. Reload it and try again.")
    return form


async def audit(request: Request, action: str, outcome: str, target: str | None = None) -> None:
    """Write the dashboard action, outcome, target and client address to SQLite.

    Args:
        request: Incoming ASGI request.
        action: Kind of dashboard action
        outcome: Safe label for the result
        target: Optional provider or app identifier.

    Raises:
        sqlite3.Error: The audit write fails.
    """
    await request.app.state.gateway.ledger.audit(action, outcome, target, client_of(request))


def render(
    request: Request, name: str, context: dict[str, Any] | None = None, status: int = 200
) -> HTMLResponse:
    """Render an admin template with the gateway version in its context.

    Args:
        request: Incoming ASGI request.
        name: Template path under the package's templates directory
        context: Additional values exposed to the template
        status: HTTP status for the response.

    Returns:
        The HTML response with the requested status.
    """
    ctx = {"version": __version__, **(context or {})}
    return templates.TemplateResponse(request, name, ctx, status_code=status)


def _admin_key(request: Request) -> bytes | None:
    """Read the configured admin key as bytes for constant-time comparison.

    Args:
        request: Incoming ASGI request.

    Returns:
        Trimmed key bytes or None when the dashboard is disabled.
    """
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
    """Serve the dashboard's installable web app manifest.

    Returns:
        The manifest as a JSON response.
    """
    return JSONResponse(MANIFEST, media_type="application/manifest+json")


@router.get("/login")
async def login_page(request: Request):
    """Choose the login page, disabled page or signed-in redirect.

    Args:
        request: Incoming ASGI request.

    Returns:
        HTML for the login state or a redirect to the overview.
    """
    if _admin_key(request) is None:
        return render(request, "admin/off.html", status=503)
    if request.app.state.admin_sessions.get(request.cookies.get(COOKIE)):
        return RedirectResponse("/admin", status_code=303)
    return render(request, "admin/login.html")


@router.post("/login")
async def login(request: Request):
    """Validate an admin sign-in, enforce throttling, audit the result and issue the session cookie.

    Args:
        request: Incoming ASGI request.

    Returns:
        The login error page or a redirect with an authenticated cookie.

    Raises:
        FormError: The origin or submitted form is invalid.
        sqlite3.Error: The sign-in audit cannot be written.
    """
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
    """Drop the current session, audit sign-out and clear the browser cookie.

    Args:
        request: Incoming ASGI request.
        _: Validated same-origin form with its CSRF token.

    Returns:
        A redirect to the sign-in page.

    Raises:
        sqlite3.Error: The sign-out audit cannot be written.
    """
    request.app.state.admin_sessions.drop(request.cookies.get(COOKIE))
    await audit(request, "logout", "ok")
    response = RedirectResponse("/admin/login", status_code=303)
    response.delete_cookie(COOKIE, path="/admin")
    return response


@router.get("")
async def home(request: Request, session: Annotated[Session, Depends(current_session)]):
    """Render the dashboard overview: counts, the newest model report and the audit log.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.

    Returns:
        The overview HTML response.

    Raises:
        sqlite3.Error: The audit rows cannot be read.
    """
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
            "report": await asyncio.to_thread(latest, state.settings.data_dir),
            "audit": await gw.ledger.recent_audit(25),
        },
    )


# --- model report ---------------------------------------------------------------


@router.get("/models")
async def models(request: Request, session: Annotated[Session, Depends(current_session)]):
    """Show the newest weekly model report in full.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.

    Returns:
        The model report page, or its empty state before the first run.
    """
    state = request.app.state
    # Read the run's state before the report, so a page that says "done" has the new report.
    running, error = state.model_check.running, state.model_check.error
    report = await asyncio.to_thread(latest, state.settings.data_dir)
    return render(
        request,
        "admin/models.html",
        {
            "csrf": session.csrf,
            "page": "models",
            "report": report,
            "running": running,
            "error": error,
        },
    )


@router.post("/models/check")
async def run_model_check(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    _: Annotated[dict, Depends(checked_form)],
):
    """Start the model check in the background and return to the report page.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        _: Validated same-origin form authorizing the check.

    Returns:
        A redirect to the report page, which refreshes itself until the check ends.

    Raises:
        sqlite3.Error: The audit row cannot be written.
    """
    started = request.app.state.model_check.start()
    await audit(request, "model_check", "ok" if started else "already_running")
    return RedirectResponse("/admin/models", status_code=303)


# --- provider keys -------------------------------------------------------------

KEY_NOTICES = {
    "saved": "The provider accepted the new {provider} key. If it can't be charged, "
    "tick Free on its card.",
    "unchecked": "The {provider} key is saved. Verify it in the provider console before use.",
    "free": "The {provider} key is marked Free. HailIQ won't make paid calls with it.",
    "billing": "The billing settings for {provider} are saved.",
    "removed": "The {provider} key is removed. Models from {provider} are skipped until a key "
    "is set again.",
}


def _known_provider(provider: str) -> str:
    """Validate the key slot from a dashboard route.

    Args:
        provider: Provider identifier or a named slot such as `openrouter__paid`.

    Returns:
        The supported slot.

    Raises:
        FormError: The provider is unknown.
    """
    if provider not in KEY_SLOTS:
        raise FormError(404, "HailIQ doesn't know that provider.")
    return provider


def _voices_confirmed(state: Any, slot: str, routes: dict[str, list[str]]) -> bool | None:
    """Tell whether a key's Free confirmation covers the provider's ready-made voices.

    Args:
        state: Application state.
        slot: Key slot.
        routes: What a confirmation for the key has to cover, from free_routes().

    Returns:
        None when a confirmation of this key has no voices to cover.
    """
    route = voices_route(secret_provider(slot))
    names = [name for name, models in routes.items() if route in models]
    store = state.settings.keystore
    if not names:
        return None
    return all(store.verified_free_key(slot, name, route) for name in names)


def _review_token(session: Session, slot: str, identity: bytes, routes: dict, billing: str) -> str:
    """Fingerprint what a billing form shows: the key, the models it covers and its settings.

    Args:
        session: Admin session; its CSRF token keys the hash, so the page gives away nothing
            about the provider key.
        slot: Key slot.
        identity: Digest of the key in the slot.
        routes: Free models that use the key, by credential profile.
        billing: The key's current billing settings, so a form left open in another tab can't
            bring back a Free tick that was withdrawn.

    Returns:
        A hex token to send with the form and compare on save.
    """
    shown = json.dumps([slot, identity.hex(), routes, billing], sort_keys=True).encode()
    return hmac.new(session.csrf.encode(), shown, hashlib.sha256).hexdigest()


async def keys_page(
    request: Request,
    session: Session,
    *,
    notice: str | None = None,
    error: str | None = None,
    error_provider: str | None = None,
    status: int = 200,
):
    """Render provider key status, aliases and cooldowns with optional feedback.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        notice: Optional confirmation message
        error: Optional safe error message
        error_provider: Provider associated with the error
        status: HTTP status for the page.

    Returns:
        The provider keys page with the requested HTTP status.
    """
    state = request.app.state
    gw = state.gateway
    active = gw.cooldowns.active()
    used_by: dict[str, list[str]] = {}
    for alias, entries in gw.catalog.all_aliases().items():
        # An entry uses its credential profile's slot, or the provider's main one without a profile.
        slots = (
            gw.catalog.credentials[e.credential].secret_ref if e.credential else e.provider
            for e in entries
        )
        # A custom slot (deploy/OPERATIONS.md) has no card, so its provider's card lists it.
        shown = (slot if slot in KEY_SLOTS else secret_provider(slot) for slot in slots)
        for slot in dict.fromkeys(shown):
            used_by.setdefault(slot, []).append(alias)
    issues = verification_issues(gw.catalog, state.settings)
    # Keys whose confirmation is missing, incomplete or over: shown unticked, to be ticked again.
    unconfirmed = {
        gw.catalog.credentials[i.profile].secret_ref for i in issues if i.state != "expiring"
    }
    identities = state.settings.keystore.identities()
    routes = {slot: free_routes(slot, gw.catalog) for slot in KEY_SLOTS}
    try:
        spent = await gw.ledger.slot_spend()
    except sqlite3.Error:  # the page must still open: it is where keys get replaced
        log.error("Spend log unreadable: spend per key is missing from the keys page")
        spent = {}
    rows = [
        {
            "provider": k.provider,
            "is_set": k.is_set,
            "last4": k.last4,
            "changed_at": k.changed_at,
            "aliases": used_by.get(k.provider, []),
            "cooling": active.get(provider_key(k.provider)),
            # A slot made for paid use can't be marked free.
            "can_be_free": not k.provider.endswith("__paid"),
            "free": k.free and k.provider not in unconfirmed,
            "free_lapsed": k.free and k.provider in unconfirmed,
            "free_until": k.free_until,
            "free_models": sorted(
                {m for models in routes[k.provider].values() for m in models}
                - {voices_route(secret_provider(k.provider))}
            ),
            # None when the key has no ready-made voices, else whether Free covers them yet.
            "voices_confirmed": _voices_confirmed(state, k.provider, routes[k.provider]),
            "review": _review_token(
                session,
                k.provider,
                identities[k.provider],
                routes[k.provider],
                state.settings.keystore.billing_state(k.provider),
            )
            if k.provider in identities
            else "",
            "limit": k.limit_usd,
            "spent": spent.get(k.provider, 0.0),
            "detail": k.detail,
            "detail_label": KEY_DETAILS[k.provider].label if k.provider in KEY_DETAILS else None,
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
            "approvals": [issue.message() for issue in issues],
            "cap": gw.catalog.monthly_paid_cap_usd,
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
    """Show provider keys with feedback for the previous action.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        done: Action code from the redirect
        provider: Provider affected by that action.

    Returns:
        The provider keys page.
    """
    notice = None
    if done in KEY_NOTICES and provider in KEY_SLOTS:
        notice = KEY_NOTICES[done].format(provider=provider)
    return await keys_page(request, session, notice=notice)


@router.post("/keys/{provider}")
async def set_key(
    request: Request,
    provider: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    """Save a replacement credential and clear stale provider state.

    Use an unmetered credential check when the provider offers one.

    Args:
        request: Incoming ASGI request.
        provider: Provider identifier.
        session: Authenticated admin session.
        form: Validated dashboard form fields.

    Returns:
        A redirect after saving or a page explaining validation or persistence failure.

    Raises:
        FormError: The provider is unknown.
        sqlite3.Error: The action cannot be audited.
    """
    provider = _known_provider(provider)
    try:
        value = clean_key(provider, form.get("key", ""))
        detail = clean_detail(provider, form.get("detail", ""))
        request.app.state.settings.keystore.refuse_duplicate(provider, value)
    except KeyStoreError as exc:
        await audit(request, "key_set", "invalid", provider)
        return await keys_page(
            request, session, error=str(exc), error_provider=provider, status=400
        )
    gw = request.app.state.gateway
    base = secret_provider(provider)  # "openrouter" for the slot "openrouter__paid"
    async with request.app.state.admin_http() as client:
        result = await check_key(base, value, client, detail)
    if not result.ok:
        await audit(request, "key_set", result.outcome, provider)
        log.warning(
            "Key for %s not saved: test call %s (%s)", provider, result.outcome, result.detail
        )
        return await keys_page(
            request, session, error=result.message, error_provider=provider, status=422
        )
    try:
        request.app.state.settings.keystore.set(provider, value, detail or "")
    except KeyStoreError as exc:  # the file changed while the provider was being asked
        await audit(request, "key_set", "invalid", provider)
        return await keys_page(
            request, session, error=str(exc), error_provider=provider, status=409
        )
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
    gw.cooldowns.clear_provider(provider)
    request.app.state.balances.forget(provider)  # the balance belonged to the old key
    await audit(
        request, "key_set", result.outcome if result.outcome == "unchecked" else "ok", provider
    )
    log.info("Key for %s replaced from the dashboard", provider)
    done = "unchecked" if result.outcome == "unchecked" else "saved"
    return RedirectResponse(f"/admin/keys?done={done}&provider={provider}", status_code=303)


@router.post("/keys/{provider}/billing")
async def set_billing(
    request: Request,
    provider: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    """Mark a key as free, or set its monthly spend limit. Takes effect at once.

    Args:
        request: Incoming ASGI request.
        provider: Key slot.
        session: Authenticated admin session.
        form: Validated dashboard form fields: `free`, `not_free`, `limit` and
            `review`.

    Returns:
        A redirect after saving or a page explaining why nothing changed.

    Raises:
        FormError: The slot is unknown.
        sqlite3.Error: The action cannot be audited.
    """
    provider = _known_provider(provider)
    state = request.app.state
    free = "free" in form  # an unticked checkbox isn't sent at all
    identity = state.settings.keystore.identities().get(provider)
    routes = free_routes(provider, state.gateway.catalog)
    try:
        if identity is None:
            raise KeyStoreError("Set a key first.")
        # A tick only counts for the key, the models and the settings that were on the page.
        billing = state.settings.keystore.billing_state(provider)
        expected = _review_token(session, provider, identity, routes, billing)
        if not hmac.compare_digest(form.get("review", "").encode(), expected.encode()):
            raise KeyStoreError(
                "The key, its models or its settings changed meanwhile. Check and try again."
            )
        # The box shows unticked once a confirmation has run out. Saving it that way must not
        # quietly let paid calls use a key that was marked Free.
        lapsed = any(
            i.state != "expiring" and i.profile in routes
            for i in verification_issues(state.gateway.catalog, state.settings)
        )
        still_free = state.settings.keystore.is_free(provider) and lapsed
        if still_free and not free and "not_free" not in form:
            raise KeyStoreError("Tick Free to confirm it again, or tick that it can be charged.")
        if free and "not_free" in form:
            raise KeyStoreError("Tick one of the two, not both.")
        if free and provider.endswith("__paid"):
            raise KeyStoreError("This slot is for a paid key, so it can't be marked Free.")
        state.settings.keystore.set_billing(
            provider,
            identity=identity,
            free=free,
            limit_usd=None if free else clean_limit(form.get("limit", "")),
            routes=routes,
        )
    except (KeyStoreError, OSError) as exc:
        failed = isinstance(exc, OSError)
        await audit(request, "key_billing", "write_failed" if failed else "invalid", provider)
        if failed:
            log.error("Billing settings for %s not saved: %s", provider, type(exc).__name__)
        return await keys_page(
            request,
            session,
            error="Couldn't write the change to disk. Nothing changed." if failed else str(exc),
            error_provider=provider,
            status=500 if failed else 400,
        )
    await audit(request, "key_free" if free else "key_billing", "ok", provider)
    log.info("Billing settings for %s changed from the dashboard", provider)
    done = "free" if free else "billing"
    return RedirectResponse(f"/admin/keys?done={done}&provider={provider}", status_code=303)


@router.post("/keys/{provider}/remove")
async def remove_key(
    request: Request,
    provider: str,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    """Confirm removal, delete the credential and clear provider state.

    Args:
        request: Incoming ASGI request.
        provider: Provider identifier.
        session: Authenticated admin session.
        form: Validated dashboard form fields.

    Returns:
        A redirect or a page explaining why removal failed.

    Raises:
        FormError: The provider is unknown.
        sqlite3.Error: The action cannot be audited.
    """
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
    request.app.state.gateway.cooldowns.clear_provider(provider)
    await audit(request, "key_remove", "ok" if removed else "not_set", provider)
    if removed:
        log.info("Key for %s removed from the dashboard", provider)
    return RedirectResponse(f"/admin/keys?done=removed&provider={provider}", status_code=303)


# --- apps ----------------------------------------------------------------------------

APP_NOTICES = {"saved": "Settings for {app} saved and in use."}


def _app_settings(form: dict[str, str]) -> dict[str, Any]:
    """Normalize the dashboard's required app settings fields.

    Args:
        form: Validated dashboard form fields.

    Returns:
        The validated app policy values.

    Raises:
        FormError: A required setting is missing or invalid.
    """
    choices = {
        "enabled": {"on": True, "off": False},
        "paid_allowed": {"yes": True, "no": False},
        "counts_toward_total": {"yes": True, "no": False},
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
    # Blank means no budget, but a missing field is refused: it could silently remove one.
    if "monthly_budget" not in form:
        raise FormError(400, "The monthly budget field is missing.")
    try:
        out["monthly_budget_usd"] = clean_limit(form["monthly_budget"])
    except KeyStoreError as exc:
        raise FormError(400, f"Monthly budget: {exc}") from None
    return out


def _reload_registry(request: Request) -> None:
    """Replace the active registry with a freshly validated copy of the app file.

    Args:
        request: Incoming ASGI request.

    Raises:
        RegistryError: The registry is missing, malformed or invalid.
        OSError: The registry cannot be read.
    """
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
    """Read each app's last request time and render its settings and optional one-time key.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        notice: Optional success message
        error: Optional safe error message
        new_key: One-time key and app metadata after add or rotation
        status: HTTP status for the page.

    Returns:
        The apps page with the requested status.
    """
    registry: AppRegistry = request.app.state.registry
    seen = await request.app.state.gateway.ledger.last_seen()
    try:
        spent = await request.app.state.gateway.ledger.app_spend()
    except sqlite3.Error:  # the page must still open: it is where apps get turned off
        log.error("Spend log unreadable: spend per app is missing from the apps page")
        spent = None
    rows = [
        {
            "app": a,
            "last_seen": seen.get(a.name),
            "spent": None if spent is None else spent.get(a.name, 0.0),
        }
        for a in registry.apps()
    ]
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
    """Display registered apps and feedback from the prior action.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        done: Action code from the redirect
        app: Name of the affected app.

    Returns:
        The apps management page.
    """
    notice = None
    registry: AppRegistry = request.app.state.registry
    if done in APP_NOTICES and app and registry.get(app):
        notice = APP_NOTICES[done].format(app=app)
    return await apps_page(request, session, notice=notice)


async def _write_apps(request: Request, session: Session, action: str, target: str, write):
    """Publish an app registry change, reload it and audit the outcome.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        action: Audit action label
        target: App whose registration is changing
        write: Callback that validates and persists the registry change.

    Returns:
        The operation result and an optional error response. If it failed, the result is None.

    Raises:
        sqlite3.Error: The action cannot be audited.
    """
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
            request,
            session,
            error=(
                "The app registry directory must be writable for atomic replacement."
                if isinstance(exc, PermissionError)
                else "Couldn't write apps.yaml. Nothing changed."
            ),
            status=500,
        )
    await audit(request, action, "ok", target)
    return result, None


@router.post("/apps")
async def add_app(
    request: Request,
    session: Annotated[Session, Depends(current_session)],
    form: Annotated[dict, Depends(checked_form)],
):
    """Create an app, save its key hash and display the raw key once.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        form: Validated dashboard form fields.

    Returns:
        The updated apps page or an error response.

    Raises:
        FormError: The app settings are invalid.
        sqlite3.Error: The action cannot be audited.
    """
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
    """Update an existing app's settings without replacing its key.

    Args:
        request: Incoming ASGI request.
        name: Identifier used for this test case.
        session: Authenticated admin session.
        form: Validated dashboard form fields.

    Returns:
        A redirect after publication or an error response.

    Raises:
        FormError: The app or settings are invalid.
        sqlite3.Error: The action cannot be audited.
    """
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
    """Check confirmation, then replace an existing app's key and show the replacement once.

    Args:
        request: Incoming ASGI request.
        name: Identifier used for this test case.
        session: Authenticated admin session.
        form: Validated dashboard form fields.

    Returns:
        The apps page containing the new key or an error response.

    Raises:
        FormError: The app is unknown.
        sqlite3.Error: The action cannot be audited.
    """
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
    """Find the UTC reporting boundary for a dashboard range.

    Args:
        name: Requested dashboard reporting range
        now: Current UTC time.

    Returns:
        A UTC timestamp or None for the current month.
    """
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
    """Read the usage ledger and render app, model and budget statistics.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        range: Dashboard date window, with the current month as the default.

    Returns:
        The usage dashboard page.

    Raises:
        sqlite3.Error: The usage snapshot cannot be read.
    """
    if range not in RANGES:
        range = "month"
    gw = request.app.state.gateway
    now = datetime.now(UTC)
    report = await usage_report(
        gw, _range_start(range, now), now, apps=request.app.state.registry.apps()
    )
    tiers = {e.model: e.tier for e in gw.catalog.models()}
    served = sum(r["requests"] for r in report["by_model"])
    free = sum(r["requests"] for r in report["by_model"] if tiers.get(r["model"]) == "free")
    totals = report["totals"]
    month = report["month"]
    pct = month["percent_of_cap"]
    if month.get("paid_blocked_after_restore"):
        cap_state = ("critical", "Paid calls paused for this UTC month after a backup restore")
    elif pct is None:
        cap_state = None
    elif pct >= 100:
        cap_state = ("critical", "Cap reached")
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
    """Fetch provider balances and read recorded per-provider spend.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.

    Returns:
        The balances page with readings and availability statuses.

    Raises:
        sqlite3.Error: The spend ledger cannot be read.
    """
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
    """Invalidate cached provider balances and redirect to a fresh view.

    Args:
        request: Incoming ASGI request.
        session: Authenticated admin session.
        _: Validated same-origin form authorizing a refresh.

    Returns:
        A redirect to the balances page.
    """
    request.app.state.balances.forget()
    return RedirectResponse("/admin/balances", status_code=303)


def install(app: FastAPI) -> None:
    """Mount the dashboard routes, static assets, error handlers and security middleware.

    Args:
        app: FastAPI app whose state and routing are initialized.
    """
    app.state.admin_sessions = Sessions()
    app.state.admin_throttle = Throttle()
    # The HTTP client for key test calls and balance checks; tests swap in a mock transport.
    app.state.admin_http = lambda: httpx.AsyncClient(follow_redirects=False)
    app.state.balances = BalanceBook()
    app.state.model_check = ModelCheck(app.state.settings.data_dir)
    app.include_router(router)
    app.mount("/admin/static", StaticFiles(directory=HERE / "static"), name="admin-static")

    @app.exception_handler(LoginRequired)
    async def _login_required(request: Request, _: LoginRequired):
        """Clear an invalid admin cookie and redirect to sign-in.

        Args:
            request: Incoming ASGI request.
            _: Login requirement raised by the session dependency.

        Returns:
            A redirect that deletes the session cookie.
        """
        response = RedirectResponse("/admin/login", status_code=303)
        response.delete_cookie(COOKIE, path="/admin")
        return response

    @app.exception_handler(FormError)
    async def _form_error(request: Request, exc: FormError):
        """Render the dashboard's safe error response for a rejected form.

        Args:
            request: Incoming ASGI request.
            exc: Dashboard form failure with a safe explanation.

        Returns:
            An HTML response with the error's status.
        """
        return render(request, "admin/error.html", {"message": exc.message}, status=exc.status)

    app.add_middleware(AdminSecurityHeaders)


class AdminSecurityHeaders:
    """Apply dashboard security headers without intervening in request body reads."""

    def __init__(self, app: ASGIApp):
        """Store the downstream application.

        Args:
            app: ASGI application serving routes and static content.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Add security headers when sending an admin response.

        Args:
            scope: ASGI connection scope.
            receive: ASGI request receiver.
            send: ASGI response sender.
        """
        path = scope.get("path", "")
        if scope["type"] != "http" or (path != "/admin" and not path.startswith("/admin/")):
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            """Forward a response message, adding headers to the start event.

            Args:
                message: ASGI response message.
            """
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        await self.app(scope, receive, with_headers)
