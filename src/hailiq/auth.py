"""App-key check: every /v1 request needs `Authorization: Bearer <app key>`."""

from fastapi import Request

from .apps import App, AppRegistry
from .errors import GatewayError

_UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}


def require_app(request: Request) -> App:
    header = request.headers.get("authorization", "")
    scheme, _, key = header.partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        raise GatewayError(
            401,
            "Missing app key. Send 'Authorization: Bearer <app key>'.",
            "authentication_error",
            "missing_api_key",
            _UNAUTHORIZED,
        )
    registry: AppRegistry = request.app.state.registry
    app = registry.find(key.strip())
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
