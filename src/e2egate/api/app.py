"""Application factory for the gate API.

Run with:  uvicorn e2egate.api.app:create_app --factory

The gate configuration is loaded once at startup, from the argument or else
from the file named by the E2E_GATE_CONFIG environment variable (default
<repo>/configs/gate.yaml; configs/ is not part of the installed wheel, so a
non-editable install must set the variable).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from e2egate.api import routes
from e2egate.api.schemas import Envelope, GateRequest, ScoredRow
from e2egate.gate.config import GateConfig, load_gate_config

CONFIG_ENV_VAR = "E2E_GATE_CONFIG"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "gate.yaml"
# Two capped sides of ~250-byte rows is ~0.5 MB; anything bigger than this is not a real request.
MAX_BODY_BYTES = 1_048_576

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


def create_app(gate_config: GateConfig | None = None) -> FastAPI:
    app = FastAPI(
        title="e2egate regression gate",
        version="0.1.0",
        description="Stateless statistics service over the regression gate. It serves no dataset content.",
    )
    app.state.gate_config = _resolve_config(gate_config)

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return _json_error(413, "Request body too large.")
        return await call_next(request)

    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(Exception, _unhandled_handler)
    app.include_router(routes.router)
    return app
