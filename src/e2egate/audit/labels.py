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
        distance_m: [n, 3] mean distance between each rater path and the logged future,
            over the logged future's steps (NaN steps, from truncated paths, are skipped).
        top_is_closest: [n] True where the highest-scored rater path is also the one
            closest to the logged future.
        tied: [n] True where all raters gave every trajectory the same score.
        spread: [n] highest minus lowest score within the scenario.
    """

    distance_m: np.ndarray
    top_is_closest: np.ndarray
    tied: np.ndarray
    spread: np.ndarray


def rater_agreement(arrays: ScenarioArrays) -> RaterAgreement:
    """Compare rater paths with the logged future and score the raters' consistency."""
    n_future = arrays.n_future_steps
    distance = np.nanmean(np.linalg.norm(arrays.rat[:, :, :n_future] - arrays.gt[:, None, :, 1:3], axis=3), axis=2)
    top = np.nanargmax(np.where(np.isnan(arrays.score), -1, arrays.score), axis=1)
    closest = np.nanargmin(distance, axis=1)
    spread = np.nanmax(arrays.score, axis=1) - np.nanmin(arrays.score, axis=1)
    return RaterAgreement(distance_m=distance, top_is_closest=top == closest, tied=spread == 0, spread=spread)


def truncated_mask(arrays: ScenarioArrays) -> np.ndarray:
    """[n, 3] True where a rater path has fewer points than the logged future."""
    return arrays.rat_len < arrays.n_future_steps


def past_horizon_mask(arrays: ScenarioArrays, tolerance_s: float) -> np.ndarray:
    """[n, 3] True where a rater path ends later than the logged future (by more than the tolerance)."""
    return arrays.rat_t_last > arrays.gt[:, -1, 0][:, None] + tolerance_s
