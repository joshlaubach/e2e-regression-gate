"""Regression-adjusted robustness estimate (PLAN.md Section 6.3),
reported alongside -- never blended into -- the primary bootstrapped
estimate:

    d_i = mu_k + beta^T (x_i - xbar) + eps_i

x_i = [initial ego speed, routing command one-hot], centered within the
group. Fit by ordinary least squares (numpy lstsq).

A property worth stating explicitly since it looks surprising at first
glance: because the covariates are mean-centered *within this exact
sample*, the fitted intercept is algebraically identical to plain
mean(d), for any beta (the OLS normal equations force the residuals to
average to zero, and the covariate columns already average to zero by
construction). This is not a bug -- it is the textbook property of
regression adjustment on pre-treatment covariates: adjustment leaves the
point estimate unchanged and only explains some of its variance when the
covariates are prognostic. The value of this module is entirely in
`variance_explained_frac` being materially above 0 when speed/routing
genuinely predict the paired difference, not in moving the point
estimate itself.

This module deliberately reports no second confidence interval. The
primary interval (gate/stats.py) is a bootstrap precisely because a
normal-theory interval is not credible at these sample sizes; printing a
normal-theory interval here, next to it, would contradict that
reasoning. The informative number is how much of the within-bucket
variance the covariates explain, not a competing interval.

The champion's own score is deliberately never accepted as a covariate
here (PLAN.md is explicit: it is an outcome of the control arm, not
pre-treatment, and would bias toward the null via regression-to-the-mean).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_MIN_DISTINCT_COVARIATE_ROWS = 3
_REQUIRED_COVARIATE_COLUMNS = ("ego_speed_mps", "routing_command")


@dataclass(frozen=True)
class AdjustmentResult:
    mean_diff_adjusted: float
    variance_explained_frac: float
    available: bool
    reason: str  # empty string when available=True


def _unavailable(reason: str) -> AdjustmentResult:
    return AdjustmentResult(
        mean_diff_adjusted=float("nan"),
        variance_explained_frac=float("nan"),
        available=False,
        reason=reason,
    )


def _design_matrix(covariates: pd.DataFrame) -> pd.DataFrame:
    speed = covariates["ego_speed_mps"].astype(float)
    speed_centered = (speed - speed.mean()).rename("ego_speed_mps_centered")

    commands = covariates["routing_command"].astype(str)
    dummies = pd.get_dummies(commands, prefix="routing", drop_first=True, dtype=float)
    dummies_centered = dummies - dummies.mean()

    return pd.concat([speed_centered, dummies_centered], axis=1)


def covariate_adjusted_estimate(
    d: np.ndarray,
    covariates: pd.DataFrame,
) -> AdjustmentResult:
    """Fit the regression-adjusted model for one group.

    `covariates` must have exactly one row per element of `d`, in the
    same order (decisions.py is responsible for that alignment; this
    function does not reorder by scenario_id). Never raises for
    ordinary degenerate inputs (constant speed, a single routing
    command, too few scenarios) -- returns `available=False` with a
    human-readable `reason` instead.
    """
    d = np.asarray(d, dtype=float)
    n = d.shape[0]
    if len(covariates) != n:
        raise ValueError(
            f"covariates has {len(covariates)} row(s), d has {n}; must match exactly"
        )
    missing_cols = [c for c in _REQUIRED_COVARIATE_COLUMNS if c not in covariates.columns]
    if missing_cols:
        raise ValueError(f"covariates is missing required column(s): {missing_cols}")

    if n < _MIN_DISTINCT_COVARIATE_ROWS:
        return _unavailable(f"n={n} is too small for covariate adjustment")

    distinct_rows = covariates[list(_REQUIRED_COVARIATE_COLUMNS)].drop_duplicates().shape[0]
    if distinct_rows < _MIN_DISTINCT_COVARIATE_ROWS:
        return _unavailable(
            f"only {distinct_rows} distinct covariate value(s) among {n} scenarios "
            f"(need >= {_MIN_DISTINCT_COVARIATE_ROWS}); covariates are degenerate for this group"
        )

    design = _design_matrix(covariates)
    if design.shape[1] == 0:
        return _unavailable("no covariate variation available for this group")

    ones = np.ones((n, 1), dtype=float)
    X = np.hstack([ones, design.to_numpy(dtype=float)])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return _unavailable("covariate design matrix is rank-deficient (collinear covariates)")

    beta, _, _, _ = np.linalg.lstsq(X, d, rcond=None)
    intercept = float(beta[0])
    if not np.isfinite(intercept):
        return _unavailable("least-squares fit produced a non-finite intercept")

    fitted = X @ beta
    residuals = d - fitted
    sst = float(np.sum((d - d.mean()) ** 2))
    if sst == 0.0:
        # Constant d (e.g. the A/A placebo): no variance to explain, and
        # the point estimate is trivially mean(d) = the shared constant.
        return AdjustmentResult(
            mean_diff_adjusted=intercept,
            variance_explained_frac=0.0,
            available=True,
            reason="",
        )
    ssr = float(np.sum(residuals**2))
    variance_explained_frac = float(np.clip(1.0 - ssr / sst, 0.0, 1.0))

    return AdjustmentResult(
        mean_diff_adjusted=intercept,
        variance_explained_frac=variance_explained_frac,
        available=True,
        reason="",
    )
