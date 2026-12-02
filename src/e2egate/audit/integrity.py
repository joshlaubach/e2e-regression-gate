"""Integrity checks over the per-scenario arrays.

Each check returns the number of scenarios that fail it. Positions are metres in
the ego frame at t = 0, times seconds relative to t = 0, speeds m/s.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from e2egate.audit import labels
from e2egate.audit.config import IntegrityConfig
from e2egate.audit.kinematics import Motion
from e2egate.audit.loading import ScenarioArrays


def _count(mask: np.ndarray) -> int:
    """Number of True entries, ignoring NaN."""
    return int(np.nansum(mask))


def speed_unit_ratio(motion: Motion, cfg: IntegrityConfig) -> float:
    """Median ratio of position-implied to reported speed over the ego history.

    Close to 1 means positions are in metres, speeds in m/s and the time step is right.
    """
    n_ego = motion.n_ego_steps
    reported = motion.v_reported[:, 1:]
    denominator = np.where(reported > cfg.unit_check_min_speed_mps, reported, np.nan)
    return float(np.nanmedian(motion.v_implied[:, : n_ego - 1] / denominator))


def run_checks(
    arrays: ScenarioArrays,
    motion: Motion,
    index: pd.DataFrame,
    sequence: pd.Series,
    frames_per: np.ndarray,
    n_cameras: int,
    cfg: IntegrityConfig,
) -> dict[str, int]:
    """Count failing scenarios per check; keys are the human-readable check names."""
    ego, gt, score = arrays.ego, arrays.gt, arrays.score
    dt_tol, dt = cfg.dt_tolerance_s, cfg.expected_dt_s
    runs_past = labels.past_horizon_mask(arrays, cfg.past_horizon_tolerance_s)
    return {
        f"missing or extra camera files (not {n_cameras} per scenario)": _count(frames_per != n_cameras),
        f"fewer than {cfg.min_rater_trajectories} rater trajectories": _count(
            arrays.n_rater < cfg.min_rater_trajectories
        ),
        "NaN or missing value in ego history, future or rater scores": _count(
            np.isnan(ego).any((1, 2)) | np.isnan(gt).any((1, 2)) | np.isnan(score).any(1)
        ),
        "a rater trajectory stops before the 5 s horizon (truncated)": _count(labels.truncated_mask(arrays).any(1)),
        "a rater trajectory runs past the logged future (beyond 5.0 s)": _count(runs_past.any(1)),
        "duplicate scenario_id": int(index["scenario_id"].duplicated().sum()),
        "duplicate (sequence) shared by 2+ scenarios": int(sequence.duplicated().sum()),
        f"ego history time step not {dt:g} s": _count((np.abs(motion.dt_ego_s - dt) > dt_tol).any(1)),
        f"future time step not {dt:g} s": _count((np.abs(motion.dt_future_s - dt) > dt_tol).any(1)),
        "ego history does not end at t = 0": _count(np.abs(ego[:, -1, 0]) > cfg.time_zero_tolerance_s),
        f"ego position at t = 0 more than {cfg.origin_tolerance_m:g} m from the origin": _count(
            np.hypot(ego[:, -1, 1], ego[:, -1, 2]) > cfg.origin_tolerance_m
        ),
        "negative reported speed": _count((motion.v_reported < 0).any(1)),
        f"reported speed above {cfg.max_speed_mps:g} m/s": _count((motion.v_reported > cfg.max_speed_mps).any(1)),
        "heading outside [-pi, pi]": _count((np.abs(ego[:, :, 3]) > np.pi + cfg.heading_tolerance_rad).any(1)),
        f"implied acceleration beyond {cfg.max_accel_mps2:g} m/s^2": _count(
            (np.abs(motion.a_implied) > cfg.max_accel_mps2).any(1)
        ),
        f"teleport: implied speed above {cfg.teleport_speed_mps:g} m/s between two steps": _count(
            (motion.v_implied > cfg.teleport_speed_mps).any(1)
        ),
        f"rater score outside [{cfg.score_min:g}, {cfg.score_max:g}]": _count(
            ((score < cfg.score_min) | (score > cfg.score_max)).any(1)
        ),
    }
