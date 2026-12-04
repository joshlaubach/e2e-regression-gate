"""A second implementation of the Rater Feedback Score (PLAN.md Section
6.1, D15), written from the formulas in PLAN.md Section 1 and
cross-checked against the vendored oracle's real behavior
(test_rfs.py), not copied from it, so agreement between this module
and rfs_official.py is a genuine check, not two copies of the same bug.
If they ever disagree, the vendored oracle wins and this module gets
fixed (PLAN.md Section 6.1).

It deliberately restricts some of the oracle's generality that this
project never exercises: it uses however many rater trajectories are
given rather than padding or truncating to exactly three, it raises on
a too-short trajectory rather than duplicating the last waypoint to
pad it, and it scores one predicted trajectory at probability 1.0
rather than a probability-weighted set of candidates. Real WOD-E2E val
scenarios do not all satisfy the length restriction: some rater paths stop
early (docs/data_audit_findings.md, section 6), and this module raises on
those. Project scores come from the vendored oracle (eval/rfs_official.py),
which pads them by repeating the last waypoint; this module is only the
cross-check.

Deliberately scenario-at-a-time (loops, not batched numpy) for
readability and independence of implementation style; correctness, not
speed, is the point of "ours".

**Corrected floor semantics (D15):** PLAN.md Section 1's LaTeX,
`RFS = max(4, ...)`, is a simplification. The real rule (confirmed by
reading the vendored oracle source) only floors the score at 4.0 for a
prediction that is NOT fully within any single rater's trust region at
*both* 3s and 5s simultaneously. A prediction that IS fully within some
rater's trust region keeps its true weighted score even if that rater
gave a low label (e.g. a rater might legitimately score one of their
own acceptable trajectories a 2/10). It is not floored up to 4 just
because a nearby rater trajectory exists. This module reproduces that
exact gating, not the naive unconditional floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from e2egate.data.cache import RaterTrajectory, Waypoint

THRESHOLD_TIMES_S: tuple[float, float] = (3.0, 5.0)
BASE_THRESHOLDS_M: tuple[float, float] = (1.0, 1.8)  # at 3s, 5s respectively
LAT_MULTIPLIER = 1.0
LNG_MULTIPLIER = 4.0
DECAY_FACTOR = 0.1
MINIMUM_SCORE_OUTSIDE_TRUST_REGION = 4.0
FREQUENCY_HZ = 4

_SPEED_SCALE_LOW_MPS = 1.4
_SPEED_SCALE_HIGH_MPS = 11.0


class RfsInputError(ValueError):
    """Raised for malformed trajectory inputs (wrong length, etc.)."""


@dataclass(frozen=True)
class RfsResult:
    rfs: float
    is_fully_within_trust_region: bool


def _speed_scale(init_speed_mps: float) -> float:
    """Scales base thresholds by initial speed; exact formula matches the
    vendored oracle (get_lat_lng_thresholds), taken as ground truth since
    this is an implementation detail Waymo chose, not derivable from
    first principles."""
    raw = 0.5 + 0.5 * (init_speed_mps - _SPEED_SCALE_LOW_MPS) / (
        _SPEED_SCALE_HIGH_MPS - _SPEED_SCALE_LOW_MPS
    )
    return min(1.0, max(0.5, raw))


def _index_for_time(t_s: float) -> int:
    """0-based index of the waypoint at offset `t_s`, for the schema.py /
    cache.py convention (t = 0.25 .. 5.0s at 4Hz, 20 steps)."""
    return round(t_s * FREQUENCY_HZ) - 1


def _lng_lat_directions(
    xy: Sequence[tuple[float, float]]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Per-timestep (longitudinal, lateral) unit vectors along a path
    that is implicitly anchored at the origin (0, 0) at t=0 (mirrors the
    oracle's zero-padding). Lateral is a 90-degree CCW rotation of
    longitudinal. When displacement is zero (stopped), carries forward
    the previous timestep's direction; the very first step defaults to
    (1, 0) if the vehicle has not moved yet."""
    prev = (0.0, 0.0)
    last_lng = (1.0, 0.0)
    out = []
    for x, y in xy:
        dx, dy = x - prev[0], y - prev[1]
        mag = math.hypot(dx, dy)
        lng = last_lng if mag == 0.0 else (dx / mag, dy / mag)
        lat = (-lng[1], lng[0])
        out.append((lng, lat))
        last_lng = lng
        prev = (x, y)
    return out


def _project(vec: tuple[float, float], direction: tuple[float, float]) -> float:
    return vec[0] * direction[0] + vec[1] * direction[1]


def score(
    predicted_waypoints: Sequence[Waypoint],
    rater_trajectories: Sequence[RaterTrajectory],
    init_speed_mps: float,
) -> RfsResult:
    """Score one predicted trajectory against a scenario's rater
    trajectories.

    `predicted_waypoints` and every rater trajectory's waypoints must
    each have at least enough steps to cover t=5s at the schema.py /
    cache.py convention (0.25s spacing). Never call this for a
    failure_flag=True prediction (empty waypoints): see
    rfs_official.FAILURE_RFS / schema.py's failure contract; the floor
    for those rows is a data-contract policy, not something this
    geometric scorer can compute.

    Raises RfsInputError if `rater_trajectories` is empty or any
    trajectory is too short.
    """
    if not rater_trajectories:
        raise RfsInputError("score() requires at least one rater trajectory")

    idx3 = _index_for_time(THRESHOLD_TIMES_S[0])
    idx5 = _index_for_time(THRESHOLD_TIMES_S[1])
    if len(predicted_waypoints) <= idx5:
        raise RfsInputError(
            f"predicted_waypoints must have >= {idx5 + 1} steps, "
            f"got {len(predicted_waypoints)}"
        )

    speed_scale = _speed_scale(init_speed_mps)
    lat_thresholds = tuple(b * LAT_MULTIPLIER * speed_scale for b in BASE_THRESHOLDS_M)
    lng_thresholds = tuple(b * LNG_MULTIPLIER * speed_scale for b in BASE_THRESHOLDS_M)

    pred_xy = [(w.x, w.y) for w in predicted_waypoints]

    fully_within_any_rater = False
    best_per_timestep = [0.0, 0.0]

    for rater in rater_trajectories:
        rater_xy = [(w.x, w.y) for w in rater.waypoints]
        if len(rater_xy) <= idx5:
            raise RfsInputError(
                f"rater trajectory must have >= {idx5 + 1} steps, got {len(rater_xy)}"
            )
        directions = _lng_lat_directions(rater_xy)

        rater_in_trust_region_both = True
        for k, (t_idx, lat_tau, lng_tau) in enumerate(
            zip((idx3, idx5), lat_thresholds, lng_thresholds)
        ):
            lng_dir, lat_dir = directions[t_idx]
            rx, ry = rater_xy[t_idx]
            px, py = pred_xy[t_idx]
            vec = (px - rx, py - ry)
            lng_dist = abs(_project(vec, lng_dir))
            lat_dist = abs(_project(vec, lat_dir))
            normalized = max(lng_dist / lng_tau, lat_dist / lat_tau)
            if normalized > 1.0:
                rater_in_trust_region_both = False
            decay = DECAY_FACTOR ** max(normalized - 1.0, 0.0)
            score_kt = rater.score * decay
            if score_kt > best_per_timestep[k]:
                best_per_timestep[k] = score_kt

        if rater_in_trust_region_both:
            fully_within_any_rater = True

    rfs = sum(best_per_timestep) / 2.0
    if not fully_within_any_rater:
        rfs = max(MINIMUM_SCORE_OUTSIDE_TRUST_REGION, rfs)

    return RfsResult(rfs=rfs, is_fully_within_trust_region=fully_within_any_rater)
