"""Errors in OpenAI's shape, so OpenAI SDKs in the apps report them properly."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = logging.getLogger("hailiq")


class GatewayError(Exception):
    """Represent a safe gateway error with an OpenAI-compatible body and HTTP status."""

    def __init__(
        self,
        status: int,
        message: str,
        type_: str,
        code: str | None = None,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ):
        """Store a client-facing error and optional response metadata.

        Args:
            status: HTTP response status
            message: Safe message for the calling app
            type_: OpenAI error type
            code: Optional machine-readable error code
            headers: Optional HTTP response headers
            extra: Additional fields for the error object.
        """
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.headers = headers or {}
        self.extra = extra or {}

    def body(self) -> dict[str, Any]:
        """Serialize the gateway error for the response handler.

        Returns:
            The OpenAI-shaped error object.
        """
        return error_body(self.message, self.type, self.code, extra=self.extra)


def error_body(
    message: str,
    type_: str,
    code: str | None = None,
    param: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct an OpenAI-compatible error envelope.

    Args:
        message: Safe message displayed to the app
        type_: OpenAI error type
        code: Optional machine-readable code
        param: Optional name of an invalid input parameter
        extra: Additional fields to merge into the error.

    Returns:
        A dictionary containing the structured error.
    """
    error = {"message": message, "type": type_, "code": code, "param": param}
    error.update(extra or {})
    return {"error": error}


def install_handlers(app: FastAPI) -> None:
    """Register safe handlers for gateway, request-validation and HTTP errors.

    Args:
        app: FastAPI app receiving the exception handlers.
    """

    @app.exception_handler(GatewayError)
    async def _gateway(_: Request, exc: GatewayError):
        """Turn a gateway exception into a structured JSON response.

        Args:
            _: Incoming request supplied by FastAPI
            exc: Sanitized gateway exception.

        Returns:
            The error response with its status and headers.
        """
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        """Report the first request validation issue in OpenAI format.

        Args:
            _: Incoming request supplied by FastAPI
            exc: FastAPI validation failure.

        Returns:
            An HTTP 400 response pointing to the invalid input.
        """
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body") or None
        message = f"{loc}: {first.get('msg')}" if loc else str(first.get("msg", "Invalid request"))
        return JSONResponse(
            error_body(message, "invalid_request_error", "invalid_request", loc), status_code=400
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        """Preserve the HTTP status and headers while wrapping the detail in OpenAI format.

        Args:
            _: Incoming request supplied by FastAPI
            exc: Starlette HTTP exception.

        Returns:
            An OpenAI-compatible JSON response.
        """
        return JSONResponse(
            error_body(str(exc.detail), "invalid_request_error"),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),  # keeps Allow on a 405
        )

    @app.exception_handler(BodyLimitError)
    async def _body_limit(_: Request, exc: BodyLimitError) -> JSONResponse:
        """Render a receive-time body limit violation in OpenAI's error shape.

        Args:
            _: Incoming request.
            exc: Safe body limit failure.

        Returns:
            The HTTP 413 response.
        """
        return exc.response()


class SafeHTTP:
    """Catch unexpected HTTP failures inside Starlette's server error middleware."""

    def __init__(self, app: ASGIApp):
        """Store the downstream ASGI application.

        Args:
            app: ASGI application to call.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Send a sanitized 500 or interrupt a started response with a safe exception.

        Args:
            scope: ASGI connection scope.
            receive: ASGI request receiver.
            send: ASGI response sender.

        Raises:
            RuntimeError: A started response cannot be completed, or sending the 500 fails.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def track(message: Message) -> None:
            """Remember when headers were handed to the server and forward the message.

            Args:
                message: ASGI response message.
            """
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, track)
        except ClientDisconnect:
            return
        except Exception as exc:  # noqa: BLE001 - the server must never receive this exception
            log.error("Unhandled HTTP failure type=%s", type(exc).__name__)
        else:
            return

        if not started:
            response = JSONResponse(
                error_body("The gateway hit an internal error.", "api_error", "internal_error"),
                status_code=500,
            )
            try:
                await response(scope, receive, send)
            except Exception as exc:  # noqa: BLE001 - transport failure still needs redaction
                log.error("Could not send HTTP error type=%s", type(exc).__name__)
            else:
                return
        raise RuntimeError("HTTP response interrupted") from None


class BodyLimitError(StarletteHTTPException):
    """Safe size error that propagates through FastAPI's body parser."""

    def __init__(self, message: str, code: str, status: int = 413):
        """Capture safe response fields.

        Args:
            message: Gateway-authored error text.
            code: OpenAI error code.
            status: HTTP status.
        """
        super().__init__(status, message)
        self.code = code

    def response(self) -> JSONResponse:
        """Render the body limit rejection as OpenAI-compatible JSON.

        Returns:
            A response with the configured status and size error.
        """
        return JSONResponse(
            error_body(self.detail, "invalid_request_error", self.code),
            status_code=self.status_code,
        )


class BodyLimit:
    """Count bytes as the application consumes the body, without buffering it."""

    def __init__(self, app: ASGIApp, limit: int, path_limits: dict[str, int] | None = None):
        """Configure the default body limit and per-path overrides.

        Args:
            app: Downstream ASGI application.
            limit: Default maximum bytes.
            path_limits: Overrides for upload endpoints.
        """
        self.app = app
        self.limit = limit
        self.path_limits = path_limits or {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Reject oversized declared bodies and meter reads of streamed bodies.

        Args:
            scope: ASGI connection scope.
            receive: ASGI request receiver.
            send: ASGI response sender.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        limit = self.path_limits.get(path, self.limit)
        if path in self.path_limits:
            refusal = (
                f"The upload is over {limit // 1_000_000} MB. Compress the audio (mono 16 kHz "
                "Opus or MP3) or split it into parts."
            )
            code = "audio_too_large"
        else:
            refusal, code = f"Request body is over {limit} bytes.", "request_too_large"
        declared = dict(scope.get("headers") or []).get(b"content-length")
        rejection = None
        if declared is not None:
            try:
                length = int(declared)
                if length < 0:
                    raise ValueError
            except ValueError:
                rejection = BodyLimitError("Bad Content-Length.", "invalid_request", 400)
            else:
                if length > limit:
                    rejection = BodyLimitError(refusal, code)
        if rejection:
            await rejection.response()(scope, receive, send)
            return

        size = 0

        async def limited_receive() -> Message:
            """Return one request message and stop before forwarding excess bytes.

            Returns:
                The next ASGI message.

            Raises:
                BodyLimitError: Cumulative body bytes exceed the configured limit.
            """
            nonlocal size
            message = await receive()
            if message["type"] == "http.request":
                size += len(message.get("body", b""))
                if size > limit:
                    raise BodyLimitError(refusal, code)
            return message

        await self.app(scope, limited_receive, send)
