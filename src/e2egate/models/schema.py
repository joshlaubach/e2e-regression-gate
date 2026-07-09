"""Prediction schema: the frozen Phase-2 contract for all four model
runs (PLAN.md Section 5). This module is the cross-phase artifact
eval-stats-agent (Phase 3) reads; it does not itself score or bucket
anything.

One parquet per run (`data/predictions/<model_id>.parquet`, gitignored),
columns in `PREDICTION_COLUMNS` order:

    scenario_id        str    matches data/cache's index.parquet scenario_id
    model_id           str    e.g. "kinematic", "qwen_zs_bf16"
    model_config_hash  str    short hash of the resolved model config (see model_config_hash())
    seed               int    RNG seed for this run (0 if not applicable)
    waypoints_json     str    JSON list of [t_offset_s, x, y, z]; see below
    inference_ms       float  wall-clock inference time for this scenario, milliseconds
    failure_flag       bool   True iff no usable trajectory was produced
    raw_text           str    raw model output text ("" for text-free models)

**Failure contract** (PLAN.md Section 5: "a gate that drops failures is
lying"): every scenario_id in the eval cache gets exactly one row in
every run's parquet, even on failure. On failure, `waypoints_json` is
the empty list "[]" -- this module never fabricates plausible-looking
coordinates for a prediction the model did not actually make. Phase 3's
RFS scorer is expected to treat an empty-waypoints, failure_flag=True
row as automatically earning the RFS floor (PLAN.md Section 1's
$\\mathrm{RFS} \\ge 4$ floor) rather than computing a geometric deviation
against nothing. On success, `waypoints_json` holds exactly
`FUTURE_STEPS` (20) waypoints at `FUTURE_STEP_S` (0.25s) spacing,
covering t in (0, 5s] -- the same convention as
`e2egate.data.cache.GroundTruthTrajectory`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

from e2egate.data.cache import Waypoint

# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------

# Matches e2egate.data.cache's future-trajectory convention exactly (see
# cache.py's GroundTruthTrajectory / synthetic.py's _rollout_future):
# t in (0, 5s] at 4Hz, open-closed, 20 steps.
FUTURE_STEP_S = 0.25
FUTURE_STEPS = 20
FUTURE_HORIZON_S = 5.0
FUTURE_OFFSETS: tuple[float, ...] = tuple(
    round(FUTURE_STEP_S * k, 2) for k in range(1, FUTURE_STEPS + 1)
)

# The four Section-5 runs (PLAN.md Section 5 table). Fixed order matches
# the table's presentation order; used by tests and by any code that
# needs to enumerate "all four runs" without hardcoding the list twice.
MODEL_IDS: tuple[str, ...] = (
    "kinematic",
    "qwen_zs_bf16",
    "qwen_zs_bf16_rep",
    "qwen_zs_int4",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "model_id",
    "model_config_hash",
    "seed",
    "waypoints_json",
    "inference_ms",
    "failure_flag",
    "raw_text",
)

PREDICTION_DTYPES: dict[str, str] = {
    "scenario_id": "object",
    "model_id": "object",
    "model_config_hash": "object",
    "seed": "int64",
    "waypoints_json": "object",
    "inference_ms": "float64",
    "failure_flag": "bool",
    "raw_text": "object",
}

def predictions_path(predictions_root: Path, model_id: str) -> Path:
    """The canonical parquet path for one run: <root>/<model_id>.parquet."""
    return Path(predictions_root) / f"{model_id}.parquet"


# ---------------------------------------------------------------------------
# Config hashing
# ---------------------------------------------------------------------------


def model_config_hash(config: Mapping[str, object]) -> str:
    """A short (12 hex char), deterministic hash of a resolved model
    config dict. Same config (any key order) always hashes the same;
    `default=str` lets non-JSON-native values (e.g. a dtype object) hash
    stably via their repr rather than raising.
    """
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Waypoints <-> JSON
# ---------------------------------------------------------------------------


def waypoints_to_json(waypoints: Sequence[Waypoint]) -> str:
    """Serialize a sequence of Waypoint to the waypoints_json contract:
    a JSON list of [t_offset_s, x, y, z]. Empty input serializes to "[]"
    (the failure-row contract)."""
    return json.dumps([[w.t_offset_s, w.x, w.y, w.z] for w in waypoints])


def waypoints_from_json(raw: str) -> tuple[Waypoint, ...]:
    """Inverse of waypoints_to_json. Raises ValueError (naming the bad
    payload) if `raw` is not a JSON list of 4-element [t, x, y, z] rows."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"waypoints_json is not valid JSON: {raw!r}") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"waypoints_json must decode to a list, got {type(parsed)!r}")
    waypoints = []
    for i, row in enumerate(parsed):
        if not (isinstance(row, list) and len(row) == 4):
            raise ValueError(
                f"waypoints_json[{i}] must be a 4-element [t,x,y,z] list, got {row!r}"
            )
        t, x, y, z = row
        waypoints.append(Waypoint(t_offset_s=float(t), x=float(x), y=float(y), z=float(z)))
    return tuple(waypoints)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredictionRow:
    """One scenario's prediction from one model run. Plain container --
    see validate_predictions for the actual contract checks, mirroring
    e2egate.data.index's build/validate split."""

    scenario_id: str
    model_id: str
    model_config_hash: str
    seed: int
    waypoints: tuple[Waypoint, ...]
    inference_ms: float
    failure_flag: bool
    raw_text: str

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "model_id": self.model_id,
            "model_config_hash": self.model_config_hash,
            "seed": self.seed,
            "waypoints_json": waypoints_to_json(self.waypoints),
            "inference_ms": self.inference_ms,
            "failure_flag": self.failure_flag,
            "raw_text": self.raw_text,
        }


def failure_row(
    scenario_id: str,
    model_id: str,
    model_config_hash_: str,
    seed: int,
    inference_ms: float,
    raw_text: str,
) -> PredictionRow:
    """Build a failure-contract row: empty waypoints, failure_flag=True.
    `raw_text` should still capture whatever the model actually returned
    (even if malformed), for post-hoc failure-mode analysis (PLAN.md
    Section 6.0's differential-failure-rate note) -- never blank it out."""
    return PredictionRow(
        scenario_id=scenario_id,
        model_id=model_id,
        model_config_hash=model_config_hash_,
        seed=seed,
        waypoints=(),
        inference_ms=inference_ms,
        failure_flag=True,
        raw_text=raw_text,
    )


# ---------------------------------------------------------------------------
# Rows <-> DataFrame <-> parquet
# ---------------------------------------------------------------------------


def rows_to_dataframe(rows: Sequence[PredictionRow]) -> pd.DataFrame:
    df = pd.DataFrame([r.to_dict() for r in rows], columns=list(PREDICTION_COLUMNS))
    # astype here also fixes up an empty frame's dtypes (pd.DataFrame([])
    # otherwise defaults everything to object/float64 ambiguously).
    return df.astype(PREDICTION_DTYPES)


def dataframe_to_rows(df: pd.DataFrame) -> list[PredictionRow]:
    rows = []
    for row in df.to_dict("records"):
        rows.append(
            PredictionRow(
                scenario_id=row["scenario_id"],
                model_id=row["model_id"],
                model_config_hash=row["model_config_hash"],
                seed=int(row["seed"]),
                waypoints=waypoints_from_json(row["waypoints_json"]),
                inference_ms=float(row["inference_ms"]),
                failure_flag=bool(row["failure_flag"]),
                raw_text=row["raw_text"],
            )
        )
    return rows


def write_predictions(path: Path, rows: Sequence[PredictionRow]) -> None:
    """Write a run's predictions to `path` (parquet). Creates parent
    directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_to_dataframe(rows).to_parquet(path, index=False)


def read_predictions(path: Path) -> pd.DataFrame:
    """Read a predictions parquet back as a raw DataFrame (waypoints
    stay JSON-encoded; call dataframe_to_rows for the decoded form).
    Raises FileNotFoundError naming the expected path if absent."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"field=predictions_parquet: missing file: {path}")
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredictionIssue:
    scenario_id: str
    field: str
    message: str

    def __str__(self) -> str:
        return f"scenario={self.scenario_id} field={self.field}: {self.message}"


class PredictionValidationError(ValueError):
    def __init__(self, issues: list[PredictionIssue]):
        self.issues = list(issues)
        super().__init__("\n".join(str(i) for i in self.issues))


def validate_predictions(
    df: pd.DataFrame, expected_scenario_ids: Optional[Sequence[str]] = None
) -> list[PredictionIssue]:
    """Validate a predictions DataFrame; never raises, returns the issues
    found (empty list if none). Checks performed:

      - required columns present (PREDICTION_COLUMNS)
      - if expected_scenario_ids given: exactly one row per expected
        scenario_id, no unexpected extras, no duplicates
      - per row: waypoints_json parses (waypoints_from_json)
      - per row: failure_flag=True <=> zero waypoints (the failure
        contract above)
      - per row: failure_flag=False => exactly FUTURE_STEPS waypoints
        whose t_offset_s values equal FUTURE_OFFSETS in order
      - per row: inference_ms >= 0
    """
    _TABLE = "<table>"
    issues: list[PredictionIssue] = []

    missing_cols = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    for col in missing_cols:
        issues.append(
            PredictionIssue(_TABLE, col, "required column is missing from predictions")
        )
    if missing_cols:
        return issues

    if expected_scenario_ids is not None:
        expected = list(expected_scenario_ids)
        actual = list(df["scenario_id"])
        expected_set = set(expected)
        actual_counts: dict[str, int] = {}
        for sid in actual:
            actual_counts[sid] = actual_counts.get(sid, 0) + 1

        missing = expected_set - set(actual_counts)
        for sid in sorted(missing):
            issues.append(PredictionIssue(sid, "scenario_id", "expected but no row present"))

        unexpected = set(actual_counts) - expected_set
        for sid in sorted(unexpected):
            issues.append(
                PredictionIssue(sid, "scenario_id", "row present but not an expected scenario_id")
            )

        for sid, count in actual_counts.items():
            if sid in expected_set and count != 1:
                issues.append(
                    PredictionIssue(
                        sid, "scenario_id", f"expected exactly 1 row, found {count}"
                    )
                )

    for row in df.to_dict("records"):
        sid = row.get("scenario_id", "<unknown>")

        inference_ms = row.get("inference_ms")
        if inference_ms is None or pd.isna(inference_ms):
            issues.append(PredictionIssue(sid, "inference_ms", "value is missing/NaN"))
        elif inference_ms < 0:
            issues.append(
                PredictionIssue(sid, "inference_ms", f"must be >= 0, got {inference_ms!r}")
            )

        failure_flag = bool(row.get("failure_flag"))

        try:
            waypoints = waypoints_from_json(row.get("waypoints_json", ""))
        except ValueError as exc:
            issues.append(PredictionIssue(sid, "waypoints_json", str(exc)))
            continue

        if failure_flag:
            if len(waypoints) != 0:
                issues.append(
                    PredictionIssue(
                        sid,
                        "waypoints_json",
                        f"failure_flag=True but {len(waypoints)} waypoints present "
                        f"(failure rows must have zero waypoints)",
                    )
                )
        else:
            if len(waypoints) != FUTURE_STEPS:
                issues.append(
                    PredictionIssue(
                        sid,
                        "waypoints_json",
                        f"expected exactly {FUTURE_STEPS} waypoints, got {len(waypoints)}",
                    )
                )
            else:
                offsets = tuple(w.t_offset_s for w in waypoints)
                if offsets != FUTURE_OFFSETS:
                    issues.append(
                        PredictionIssue(
                            sid,
                            "waypoints_json",
                            f"t_offset_s values {offsets!r} do not match the expected "
                            f"contract {FUTURE_OFFSETS!r}",
                        )
                    )

    return issues


def validate_predictions_or_raise(
    df: pd.DataFrame, expected_scenario_ids: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    issues = validate_predictions(df, expected_scenario_ids)
    if issues:
        raise PredictionValidationError(issues)
    return df
