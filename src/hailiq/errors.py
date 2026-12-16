"""Errors in OpenAI's shape, so OpenAI SDKs in the apps report them properly."""

import json
import logging
import traceback
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("hailiq")


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type_: str,
        code: str | None = None,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.headers = headers or {}
        self.extra = extra or {}

    def body(self) -> dict[str, Any]:
        return error_body(self.message, self.type, self.code, extra=self.extra)


def error_body(
    message: str,
    type_: str,
    code: str | None = None,
    param: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error = {"message": message, "type": type_, "code": code, "param": param}
    error.update(extra or {})
    return {"error": error}


def install_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def _gateway(_: Request, exc: GatewayError):
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []) if p != "body") or None
        message = f"{loc}: {first.get('msg')}" if loc else str(first.get("msg", "Invalid request"))
        return JSONResponse(
            error_body(message, "invalid_request_error", "invalid_request", loc), status_code=400
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return JSONResponse(
            error_body(str(exc.detail), "invalid_request_error"),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),  # keeps Allow on a 405
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        # The exception text can quote request content, so log only its type and where.
        frames = "".join(traceback.format_tb(exc.__traceback__)[-5:])
        log.error("Unhandled %s on %s\n%s", type(exc).__name__, request.url.path, frames)
        return JSONResponse(
            error_body("The gateway hit an internal error.", "api_error", "internal_error"),
            status_code=500,
        )


class BodyLimit:
    """Refuse request bodies over `limit` bytes with a 413, before anything parses them.
    The body is read here (bounded) and replayed to the app."""

    def __init__(self, app, limit: int, path_limits: dict[str, int] | None = None):
        self.app = app
        self.limit = limit
        self.path_limits = path_limits or {}

    async def _reject(self, send, status: int, message: str, code: str) -> None:
        body = json.dumps(error_body(message, "invalid_request_error", code)).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.path_limits.get(scope.get("path", ""), self.limit)
        if limit != self.limit:
            refusal = (
                f"The upload is over {limit // 1_000_000} MB. Compress the audio (mono 16 kHz "
                "Opus or MP3) or split it into parts."
            )
            code = "audio_too_large"
        else:
            refusal, code = f"Request body is over {limit} bytes.", "request_too_large"
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                return await self._reject(send, 400, "Bad Content-Length.", "invalid_request")
            if too_big:
                return await self._reject(send, 413, refusal, code)
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return  # client disconnected
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > limit:
                return await self._reject(send, 413, refusal, code)
            chunks.append(chunk)
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()  # after the body: wait for disconnect, as Starlette expects

        await self.app(scope, replay, send)
