"""Oracle RFS wrapper (PLAN.md Section 6.1, D15): thin glue between this
repo's ScenarioRecord/PredictionRow dataclasses and the vendored
official scorer in `_vendor/rater_feedback_utils.py`.

This module owns exactly one policy decision that the vendored function
itself cannot make: what to do with a failure_flag=True prediction row
(empty waypoints, per schema.py's failure contract). The oracle's shape
assumptions require a full T-step trajectory, so failures are never
passed to it; they are scored at exactly `FAILURE_RFS` (PLAN.md Section
1's RFS floor), matching schema.py's documented contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from e2egate.data.cache import ScenarioRecord
from e2egate.eval._vendor import rater_feedback_utils as _oracle
from e2egate.models import schema

FAILURE_RFS = 4.0


@dataclass(frozen=True)
class ScoreResult:
    rfs: float
    is_fully_within_trust_region: Optional[bool]  # None for failure rows


def _to_xy(waypoints) -> np.ndarray:
    return np.array([[w.x, w.y] for w in waypoints], dtype=np.float64)


def score_one(record: ScenarioRecord, prediction: schema.PredictionRow) -> ScoreResult:
    """Score one (scenario, prediction) pair against the real oracle.

    Raises ValueError if `prediction.scenario_id` doesn't match
    `record.scenario_id`, or if the scenario has no rater trajectories
    (RFS is undefined without at least one)."""
    if prediction.scenario_id != record.scenario_id:
        raise ValueError(
            f"scenario_id mismatch: record={record.scenario_id!r} "
            f"prediction={prediction.scenario_id!r}"
        )
    if prediction.failure_flag:
        return ScoreResult(rfs=FAILURE_RFS, is_fully_within_trust_region=None)
    if not record.rater_trajectories:
        raise ValueError(
            f"scenario={record.scenario_id}: no rater trajectories; RFS is undefined"
        )

    inference = _to_xy(prediction.waypoints)[None, None, :, :]  # [1, 1, T, 2]
    inference_probs = np.array([[1.0]])
    raters = [[_to_xy(rt.waypoints) for rt in record.rater_trajectories]]
    labels = [np.array([rt.score for rt in record.rater_trajectories])]
    init_speed = np.array([record.ego.speed_at_t0_mps])

    out = _oracle.get_rater_feedback_score(
        inference, inference_probs, raters, labels, init_speed
    )
    return ScoreResult(
        rfs=float(out["rater_feedback_score"][0]),
        is_fully_within_trust_region=bool(out["is_fully_within_trust_region"][0, 0]),
    )
