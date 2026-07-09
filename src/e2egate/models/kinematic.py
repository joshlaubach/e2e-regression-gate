"""kinematic.py -- the Section 5 floor baseline: constant-velocity,
constant-yaw-rate rollout from ego history, zero learned parameters,
CPU-only (PLAN.md Section 5).

**R11 guard**: `heading_rad` is derived upstream (distill_cache.py) as
`atan2(vel_y, vel_x)` and is noisy or arbitrary at near-zero ego speed
(stopped/creeping -- common in Pedestrians/Intersection buckets; the
real cache has 38/479 scenarios with `ego_speed_mps == 0` at t=0, see
docs/data_card.md). This module never trusts a heading sample at or
below `MIN_SPEED_FOR_HEADING_MPS`: it walks backward through ego history
to find the most recent step(s) that clear that threshold and anchors
both the rollout's starting heading and its constant yaw rate there,
rather than reading the raw t=0 heading blindly.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from e2egate.data.cache import EgoHistory, ScenarioRecord, Waypoint
from e2egate.models import schema

MODEL_ID = "kinematic"

# R11 guard threshold: below this speed, atan2(vel_y, vel_x) is noise,
# not signal (the velocity vector's direction is poorly conditioned when
# its magnitude is near zero). 0.3 m/s is a fast-walk pace: comfortably
# above sensor/derivative jitter at a stop, comfortably below "actually
# driving." A judgment call, documented rather than tuned against any
# score (this is a zero-learned-parameter floor baseline).
MIN_SPEED_FOR_HEADING_MPS = 0.3


def _wrap_angle(angle_rad: float) -> float:
    """Wrap an angle difference to (-pi, pi], so a heading estimate
    crossing the +pi/-pi seam doesn't produce a spurious near-2*pi yaw
    rate."""
    return (angle_rad + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class HeadingEstimate:
    heading_rad: float
    yaw_rate_rad_s: float
    n_good_steps: int  # how many history steps cleared the speed threshold


def estimate_heading_and_yaw_rate(ego: EgoHistory) -> HeadingEstimate:
    """R11-safe heading/yaw-rate estimate from ego history.

    Uses only steps with `speed_mps > MIN_SPEED_FOR_HEADING_MPS` ("good"
    steps, in time order since ego.steps is earliest-first per cache.py).
    `heading_rad` is the most recent good step's heading; `yaw_rate` is
    estimated from the last two good steps via an angle-wrap-safe finite
    difference (using the two most recent rather than e.g. a full-history
    average, since a floor baseline's job is to reflect the vehicle's
    *current* turn rate, not a smoothed history of it).

    Degenerate cases (handled explicitly, never silently guessed):
      - 0 good steps: heading_rad=0.0, yaw_rate=0.0. Nothing in this
        scenario's recent history clears the threshold, so there is no
        non-degenerate heading to read; in practice this coincides with
        speed0 itself being at/near zero (see rollout()), so the chosen
        heading barely affects the output either way.
      - 1 good step: that step's heading, yaw_rate=0.0 (a single sample
        cannot support a rate estimate).
    """
    good = [s for s in ego.steps if s.speed_mps > MIN_SPEED_FOR_HEADING_MPS]
    if not good:
        return HeadingEstimate(heading_rad=0.0, yaw_rate_rad_s=0.0, n_good_steps=0)
    if len(good) == 1:
        return HeadingEstimate(
            heading_rad=good[-1].heading_rad, yaw_rate_rad_s=0.0, n_good_steps=1
        )
    a, b = good[-2], good[-1]
    dt = b.t_offset_s - a.t_offset_s
    if dt <= 0:
        # ego.steps is contractually earliest-first (cache.py); a
        # non-positive dt between two distinct good steps means the
        # input violates that contract.
        raise ValueError(
            f"ego history steps out of time order: t={a.t_offset_s} then t={b.t_offset_s}"
        )
    yaw_rate = _wrap_angle(b.heading_rad - a.heading_rad) / dt
    return HeadingEstimate(
        heading_rad=b.heading_rad, yaw_rate_rad_s=yaw_rate, n_good_steps=len(good)
    )


def rollout(ego: EgoHistory) -> tuple[Waypoint, ...]:
    """Constant-velocity, constant-yaw-rate rollout: 5s at 4Hz (20
    waypoints, matching schema.FUTURE_OFFSETS exactly). Speed is held at
    `ego.speed_at_t0_mps` for the whole horizon -- a floor baseline is
    not expected to anticipate braking or acceleration, only to give the
    gate a zero-learned-parameter sanity anchor."""
    speed0 = ego.speed_at_t0_mps
    est = estimate_heading_and_yaw_rate(ego)

    pos = [0.0, 0.0]
    heading = est.heading_rad
    waypoints = []
    for t in schema.FUTURE_OFFSETS:
        heading += est.yaw_rate_rad_s * schema.FUTURE_STEP_S
        vx = speed0 * math.cos(heading)
        vy = speed0 * math.sin(heading)
        pos[0] += vx * schema.FUTURE_STEP_S
        pos[1] += vy * schema.FUTURE_STEP_S
        waypoints.append(Waypoint(t_offset_s=t, x=pos[0], y=pos[1], z=0.0))
    return tuple(waypoints)


def config_dict() -> dict:
    """The resolved config for this run, hashed by schema.model_config_hash
    and recorded verbatim so a run can be reproduced/audited later.
    MIN_SPEED_FOR_HEADING_MPS is a fixed module constant (not a runtime
    knob -- there is exactly one kinematic baseline), reported here so
    the hash changes if that constant is ever revised."""
    return {
        "model_id": MODEL_ID,
        "min_speed_for_heading_mps": MIN_SPEED_FOR_HEADING_MPS,
        "future_step_s": schema.FUTURE_STEP_S,
        "future_steps": schema.FUTURE_STEPS,
    }


def predict_one(
    record: ScenarioRecord, *, config_hash: Optional[str] = None
) -> schema.PredictionRow:
    """Run the kinematic baseline on one scenario. Never fails (no
    learned model, no external call -- rollout() is a closed-form
    computation over already-validated ego history), so failure_flag is
    always False here."""
    if config_hash is None:
        config_hash = schema.model_config_hash(config_dict())
    t0 = time.perf_counter()
    waypoints = rollout(record.ego)
    inference_ms = (time.perf_counter() - t0) * 1000.0
    return schema.PredictionRow(
        scenario_id=record.scenario_id,
        model_id=MODEL_ID,
        model_config_hash=config_hash,
        seed=0,
        waypoints=waypoints,
        inference_ms=inference_ms,
        failure_flag=False,
        raw_text="",
    )


def predict_all(records: Iterable[ScenarioRecord]) -> list[schema.PredictionRow]:
    """Run the kinematic baseline over every record, in iteration order."""
    config_hash = schema.model_config_hash(config_dict())
    return [predict_one(r, config_hash=config_hash) for r in records]


class KinematicPredictor:
    """Adapter satisfying runner.Predictor (a `model_id` attribute plus a
    `predict_one(record)` method), so kinematic runs through the exact
    same run_predictor_on_cache loop as the qwen_zeroshot runs (one
    shared loop, one shared parquet-writing path, PLAN.md Section 5)."""

    model_id = MODEL_ID

    def __init__(self):
        self._config_hash = schema.model_config_hash(config_dict())

    def predict_one(self, record: ScenarioRecord) -> schema.PredictionRow:
        return predict_one(record, config_hash=self._config_hash)
