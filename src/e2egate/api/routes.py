"""HTTP routes: /health, /power and POST /gate.

The route handlers are plain `def` (not `async def`) so FastAPI runs the
CPU-bound gate in its worker thread pool instead of blocking the event loop.
Nothing is persisted and no file path is ever read from a request.
"""

from __future__ import annotations

import logging
import math
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from e2egate.api.schemas import (
    MAX_ROWS_PER_SIDE,
    Envelope,
    GateData,
    GateRequest,
    GroupResult,
    Health,
    PowerData,
    ScoredRow,
)
from e2egate.eval import scoring
from e2egate.gate import decisions
from e2egate.gate import power as gate_power

logger = logging.getLogger("e2egate.api")

GATE_ERROR_TEXT = (
    "The gate could not be run on the supplied data. Check that control and treatment cover the same "
    "scenario ids, each exactly once, and agree on every scenario's cluster."
)
INTERNAL_ERROR_TEXT = "Internal error."

router = APIRouter()


def _finite_or_none(value: Any) -> Any:
    """JSON-safe scalar: numpy -> python, NaN/inf/NA -> None."""
    if value is None or value is pd.NA:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _group_result(record: dict[str, Any]) -> GroupResult:
    clean = {key: _finite_or_none(value) for key, value in record.items()}
    sensitivity = {key: clean.pop(key) for key in [k for k in clean if k.startswith("verdict_delta_")]}
    return GroupResult(**clean, sensitivity=sensitivity)


def _scored_frame(rows: list[ScoredRow]) -> pd.DataFrame:
    records = [row.model_dump(mode="json") for row in rows]
    return pd.DataFrame.from_records(records, columns=list(scoring.SCORED_COLUMNS))


@router.get("/health", response_model=Health, summary="Liveness probe")
def health() -> Health:
    return Health(status="ok")


@router.get(
    "/power",
    response_model=Envelope[PowerData],
    summary="Closed-form power and sample size",
    description=(
        "Minimum detectable effect at `n` and the smallest sample size `n_star` that detects a regression of "
        "size `delta`, from the gate's closed-form normal approximation. Values that do not exist (for "
        "example an unreachable target) are returned as null with `achievable` false."
    ),
)
def power(
    n: Annotated[int, Query(ge=2, le=10_000_000, description="Sample size (paired scenarios), at least 2.")],
    sigma: Annotated[
        float, Query(ge=0, le=1e6, allow_inf_nan=False, description="Standard deviation of the paired differences.")
    ],
    delta: Annotated[
        float, Query(gt=0, le=1e6, allow_inf_nan=False, description="Regression size to detect, in RFS points.")
    ],
    alpha_corrected: Annotated[
        float,
        Query(
            gt=0,
            lt=1,
            allow_inf_nan=False,
            description=(
                "The per-group significance level AFTER Bonferroni correction (alpha divided by the number of "
                "groups, 12 in the gate), not the family-wise alpha."
            ),
        ),
    ],
    power: Annotated[float, Query(gt=0, lt=1, allow_inf_nan=False, description="Target power.")],
) -> Envelope[PowerData]:
    mde = _finite_or_none(gate_power.mde_normal_approx(n, sigma, alpha_corrected, power))
    n_star = _finite_or_none(gate_power.n_star_normal_approx(sigma, delta, alpha_corrected, power))
    data = PowerData(n_star=n_star, mde_at_n=mde, achievable=n_star is not None and mde is not None)
    return Envelope[PowerData](data=data)


@router.post(
    "/gate",
    response_model=Envelope[GateData],
    summary="Run the regression gate on caller-supplied scored rows",
    description=(
        "Runs the full gate (bootstrap CI, sign-flip permutation test, power report) over the supplied "
        f"scored rows, at most {MAX_ROWS_PER_SIDE} per side, and returns the 12-group table and the ship "
        "recommendation. The service holds no data of its own and persists nothing. The work per request is "
        "CPU-bound: rate limiting and request timeouts belong to the deployment (reverse proxy or gateway)."
    ),
    responses={400: {"model": Envelope[GateData]}, 413: {"model": Envelope[GateData]}},
)
def gate(request: Request, body: GateRequest):
    control = _scored_frame(body.control)
    treatment = _scored_frame(body.treatment)
    try:
        result = decisions.run_gate(control, treatment, request.app.state.gate_config, rng_seed=body.seed)
    except ValueError:
        # The message can carry scenario ids: keep it in the server log, never in the response.
        logger.exception("gate rejected the supplied rows")
        return JSONResponse(status_code=400, content=Envelope[GateData](error=GATE_ERROR_TEXT).model_dump())
    table = [_group_result(record) for record in result.table.to_dict("records")]
    data = GateData(
        ship_recommendation=result.ship_recommendation,
        blocking_groups=list(result.blocking_groups),
        table=table,
    )
    return Envelope[GateData](data=data)
