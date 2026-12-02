"""Application factory for the gate API.

Run with:  uvicorn e2egate.api.app:create_app --factory

The gate configuration is loaded once at startup, from the argument or else
from the file named by the E2E_GATE_CONFIG environment variable (default
<repo>/configs/gate.yaml; configs/ is not part of the installed wheel, so a
non-editable install must set the variable).
"""

from __future__ import annotations

import http
import logging
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from e2egate.api import routes
from e2egate.api.schemas import Envelope, GateRequest, ScoredRow
from e2egate.gate.config import GateConfig, load_gate_config

CONFIG_ENV_VAR = "E2E_GATE_CONFIG"
DOCS_ENV_VAR = "E2E_GATE_DOCS"  # set to 0 to turn off /docs, /redoc and /openapi.json
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "gate.yaml"
# Two capped sides of ~250-byte rows is ~0.5 MB; anything bigger than this is not a real request.
MAX_BODY_BYTES = 1_048_576
BODY_TOO_LARGE_TEXT = "Request body too large."
MALFORMED_TEXT = "Malformed request body."

logger = logging.getLogger("e2egate.api")

# Only these names may appear in a validation message; anything else in a
# location (an unknown key the client invented) could echo request content.
_KNOWN_LOC_NAMES = frozenset(
    {"body", "query", "control", "treatment", "seed", "n", "sigma", "delta", "alpha_corrected", "power"}
    | set(ScoredRow.model_fields)
    | set(GateRequest.model_fields)
)


def _resolve_config(gate_config: GateConfig | None) -> GateConfig:
    if gate_config is not None:
        return gate_config
    path = Path(os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    if not path.is_file():
        raise RuntimeError(f"gate config not found at {path}; set {CONFIG_ENV_VAR} to a gate.yaml path")
    return load_gate_config(path)


def _safe_issue(error: dict) -> str:
    loc = ".".join(str(p) for p in error.get("loc", ()) if isinstance(p, int) or p in _KNOWN_LOC_NAMES)
    return f"{loc or 'request'} ({error.get('type', 'invalid')})"


def _json_error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=Envelope[None](error=message).model_dump())


async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default 422 body echoes each offending input value; this one reports only
    # which field failed and the error code.
    issues = "; ".join(_safe_issue(e) for e in exc.errors()[:10])
    return _json_error(422, f"Invalid request: {issues}")


async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled error serving %s", request.url.path, exc_info=exc)
    return _json_error(500, routes.INTERNAL_ERROR_TEXT)


async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # 404, 405 and friends: the status phrase only, never `detail` (which can name the path or body).
    response = _json_error(exc.status_code, http.HTTPStatus(exc.status_code).phrase)
    response.headers.update(exc.headers or {})
    return response


async def _recursion_handler(request: Request, exc: RecursionError) -> JSONResponse:
    # Deeply nested JSON exhausts the parser's recursion limit: a bad request, not a server fault.
    return _json_error(400, MALFORMED_TEXT)


class BodyLimitMiddleware:
    """Pure ASGI cap on the request body, counted from the bytes actually received.

    A declared Content-Length over the cap is refused at once; chunked bodies (no
    Content-Length) are counted as they stream in. Once the cap is passed the app is told the
    client disconnected, and whatever it then answers is replaced by a 413.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await _json_error(413, BODY_TOO_LARGE_TEXT)(scope, receive, send)
            return

        seen = 0
        exceeded = False
        answered = False

        async def counting_receive() -> Message:
            nonlocal seen, exceeded
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    exceeded = True
                    return {"type": "http.disconnect"}
            return message

        async def send_or_replace(message: Message) -> None:
            nonlocal answered
            if not exceeded:
                await send(message)
            elif not answered:
                answered = True
                await _json_error(413, BODY_TOO_LARGE_TEXT)(scope, receive, send)

        try:
            await self.app(scope, counting_receive, send_or_replace)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not answered:
            await _json_error(413, BODY_TOO_LARGE_TEXT)(scope, receive, send)


def create_app(gate_config: GateConfig | None = None) -> FastAPI:
    docs_on = os.environ.get(DOCS_ENV_VAR, "1") != "0"
    app = FastAPI(
        title="e2egate regression gate",
        version="0.1.0",
        description="Stateless statistics service over the regression gate. It serves no dataset content.",
        docs_url="/docs" if docs_on else None,
        redoc_url="/redoc" if docs_on else None,
        openapi_url="/openapi.json" if docs_on else None,
    )
    app.state.gate_config = _resolve_config(gate_config)
    app.add_middleware(BodyLimitMiddleware)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(RecursionError, _recursion_handler)
    app.add_exception_handler(Exception, _unhandled_handler)
    app.include_router(routes.router)
    return app
