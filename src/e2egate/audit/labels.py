"""Audit of the rater-scored trajectories against the logged future.

Frame: ego frame at t = 0, metres and seconds. Rater trajectories do not all have
the logged future's length: most run one step past it and some stop early.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from e2egate.audit.loading import ScenarioArrays


@dataclass(frozen=True)
class RaterAgreement:
    """How the raters' trajectories relate to the logged future and to each other.

    Attributes:
        distance_m: [n, 3] mean distance between each rater path and the logged future, over
            the steps every present rater reached (so the three are comparable). NaN for a
            missing rater.
        top_is_closest: [n] True where the highest-scored rater path is also the one
            closest to the logged future. False wherever ``ranked`` is False.
        tied: [n] True where all raters gave every trajectory the same score.
        spread: [n] highest minus lowest score within the scenario (NaN without scores).
        ranked: [n] True where there is a single highest-scored path to compare, so the
            "is the top path the closest" question has an answer. Average ``top_is_closest``
            over this mask only.
    """

    distance_m: np.ndarray
    top_is_closest: np.ndarray
    tied: np.ndarray
    spread: np.ndarray
    ranked: np.ndarray


def _mean_distance_over_shared_steps(arrays: ScenarioArrays) -> np.ndarray:
    """[n, 3] mean distance to the logged future over the steps all present raters reached."""
    n_future = arrays.n_future_steps
    paths = np.full((arrays.n, arrays.rat.shape[1], n_future, 2), np.nan)
    kept = min(n_future, arrays.rat.shape[2])
    paths[:, :, :kept] = arrays.rat[:, :, :kept]
    present = arrays.rat_len > 0
    shared = np.where(present, np.minimum(arrays.rat_len, n_future), n_future).min(axis=1)
    in_range = np.arange(n_future)[None, :] < shared[:, None]  # [n, steps]
    gap = np.linalg.norm(paths - arrays.gt[:, None, :, 1:3], axis=3)
    gap = np.where(in_range[:, None, :], gap, np.nan)
    valid = ~np.isnan(gap)
    count = valid.sum(axis=2)
    total = np.where(valid, gap, 0.0).sum(axis=2)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def rater_agreement(arrays: ScenarioArrays) -> RaterAgreement:
    """Compare rater paths with the logged future and score the raters' consistency."""
    distance = _mean_distance_over_shared_steps(arrays)
    score = arrays.score
    no_score = np.isnan(score).all(axis=1)
    highest = np.where(np.isnan(score), -np.inf, score).max(axis=1)
    lowest = np.where(np.isnan(score), np.inf, score).min(axis=1)
    spread = np.where(no_score, np.nan, highest - lowest)
    ranked = ~no_score & ((score == highest[:, None]).sum(axis=1) == 1)
    top = np.argmax(np.where(np.isnan(score), -np.inf, score), axis=1)
    closest = np.argmin(np.where(np.isnan(distance), np.inf, distance), axis=1)
    comparable = ranked & ~np.isnan(distance[np.arange(arrays.n), top])
    return RaterAgreement(
        distance_m=distance,
        top_is_closest=comparable & (top == closest),
        tied=spread == 0,
        spread=spread,
        ranked=ranked,
    )


def truncated_mask(arrays: ScenarioArrays) -> np.ndarray:
    """[n, 3] True where a rater path has points but fewer than the logged future.

    A missing rater (no points at all) is not counted as truncated.
    """
    return (arrays.rat_len > 0) & (arrays.rat_len < arrays.n_future_steps)


def past_horizon_mask(arrays: ScenarioArrays, tolerance_s: float) -> np.ndarray:
    """[n, 3] True where a rater path ends later than the logged future (by more than the tolerance)."""
    return arrays.rat_t_last > arrays.gt[:, -1, 0][:, None] + tolerance_s
