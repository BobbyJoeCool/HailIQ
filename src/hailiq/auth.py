"""Key checks: /v1 needs an app key; /usage needs the admin key from .env."""

import hmac

from fastapi import Request

from .apps import App, AppRegistry
from .errors import GatewayError

_UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}


def _bearer(request: Request, what: str) -> str:
    """Extract and trim a bearer credential from the Authorization header.

    Args:
        request: Incoming ASGI request.
        what: Credential label used in a client-facing error.

    Returns:
        The raw key supplied by the caller.

    Raises:
        GatewayError: The header is missing a bearer key.
    """
    header = request.headers.get("authorization", "")
    scheme, _, key = header.partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        raise GatewayError(
            401,
            f"Missing {what}. Send 'Authorization: Bearer <{what}>'.",
            "authentication_error",
            "missing_api_key",
            _UNAUTHORIZED,
        )
    return key.strip()


def require_app(request: Request) -> App:
    """Authenticate the bearer key and attach the app name to request state.

    Args:
        request: Incoming ASGI request.

    Returns:
        The enabled application associated with the key.

    Raises:
        GatewayError: The key is missing, invalid or belongs to a disabled app.
    """
    key = _bearer(request, "app key")
    registry: AppRegistry = request.app.state.registry
    app = registry.find(key)
    if app is None:
        raise GatewayError(
            401, "Invalid app key.", "authentication_error", "invalid_api_key", _UNAUTHORIZED
        )
    if not app.enabled:
        raise GatewayError(
            403,
            f"App '{app.name}' is disabled on this gateway.",
            "permission_error",
            "app_disabled",
        )
    request.state.app_name = app.name
    return app


def require_admin(request: Request) -> None:
    """Authenticate a gateway administrator with the separately configured admin key.

    Args:
        request: Incoming ASGI request.

    Raises:
        GatewayError: The key is missing, invalid, an app key, or admin access is disabled.
    """
    key = _bearer(request, "admin key")
    registry: AppRegistry = request.app.state.registry
    if registry.find(key) is not None:
        raise GatewayError(
            403,
            "App keys cannot read usage. Use the admin key.",
            "permission_error",
            "admin_key_required",
        )
    admin = request.app.state.settings.hailiq_admin_key
    if admin is None:
        raise GatewayError(
            503,
            "Usage is turned off: HAILIQ_ADMIN_KEY is not set on the gateway.",
            "api_error",
            "admin_key_not_configured",
        )
    expected = admin.get_secret_value().strip().encode()
    if not hmac.compare_digest(key.encode(), expected):
        raise GatewayError(
            401, "Invalid admin key.", "authentication_error", "invalid_api_key", _UNAUTHORIZED
        )
