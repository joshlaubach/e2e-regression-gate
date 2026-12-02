"""Request and response models for the gate API (Pydantic v2).

Inputs are strict on purpose: unknown fields are rejected, numbers must be
finite, `cluster` must be one of `e2egate.data.taxonomy.CLUSTERS`, and each
side of a gate request is capped at MAX_ROWS_PER_SIDE rows.
"""

from __future__ import annotations

from enum import Enum
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from e2egate.data import taxonomy

MAX_ROWS_PER_SIDE = 1_000
MAX_SEED = 2**32 - 1

Verdict = Literal["PASS", "FAIL", "INCONCLUSIVE", "NO-TEST"]
ShipRecommendation = Literal["SHIP", "HOLD", "NO-SHIP"]
RFS_MIN, RFS_MAX = 0.0, 10.0

# One enum member per canonical cluster, so OpenAPI lists the allowed values.
Cluster = Enum("Cluster", {name: name for name in taxonomy.CLUSTERS}, type=str)

T = TypeVar("T")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScoredRow(_Strict):
    """One scored prediction: the columns of e2egate.eval.scoring.SCORED_COLUMNS."""

    scenario_id: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=64)
    cluster: Cluster
    rfs: float = Field(ge=RFS_MIN, le=RFS_MAX, allow_inf_nan=False)
    is_fully_within_trust_region: StrictBool | None = None
    failure_flag: StrictBool


class GateRequest(_Strict):
    control: list[ScoredRow] = Field(min_length=1, max_length=MAX_ROWS_PER_SIDE)
    treatment: list[ScoredRow] = Field(min_length=1, max_length=MAX_ROWS_PER_SIDE)
    seed: int = Field(default=0, ge=0, le=MAX_SEED, description="Seeds every bootstrap and permutation step.")


class GroupResult(BaseModel):
    """One row of the gate table. Non-finite statistics are null."""

    group: str
    n: int
    mean_diff: float | None
    ci_lo: float | None
    ci_hi: float | None
    p_sign_flip: float | None
    verdict: Verdict
    annotation: str | None
    mde: float | None
    n_star: float | None
    n_nonzero: int
    structurally_underpowered: bool
    mean_diff_adjusted: float | None
    variance_explained_frac: float | None
    adjustment_note: str | None
    sensitivity: dict[str, str] = Field(description="Verdict at each sensitivity margin, keyed by column name.")


class GateData(BaseModel):
    ship_recommendation: ShipRecommendation
    blocking_groups: list[str]
    table: list[GroupResult]


class PowerData(BaseModel):
    n_star: float | None = Field(description="Smallest n that detects `delta`; null when unreachable.")
    mde_at_n: float | None = Field(description="Minimum detectable effect at `n`; null when undefined.")
    achievable: bool


class Envelope(BaseModel, Generic[T]):
    """Every JSON response: exactly one of `data` and `error` is non-null."""

    data: T | None = None
    error: str | None = None


class Health(BaseModel):
    status: str
