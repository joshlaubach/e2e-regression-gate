"""Power/MDE honesty (PLAN.md Section 6.4): for each group, the minimum
detectable effect (MDE) the corrected sign-flip test can detect with
`power_target` power at the group's actual n and empirical spread, plus
an exact feasibility check, and -- when the group cannot really resolve
a delta-sized regression -- the inverted n* needed to.

The MDE is a single closed-form number (a standard one-sample power
formula using a normal approximation to the sampling distribution of
the *mean* of the differences -- weaker than assuming the individual
RFS scores are normal, and it improves with n via the central limit
theorem). This closed form is validated by a brute-force simulation of
the actual sign-flip test, kept in tests/test_gate_stats.py as a
calibration check rather than shipped here: "validated by simulation"
stays a real, checked claim without carrying a simulation's own
implementation risk into the reported number.

That risk was concrete, not hypothetical: an earlier version of this
module estimated the MDE by re-centering the observed d before
shifting it by a candidate effect size. Re-centering destroys exactly
the tie structure that makes the real sign-flip test weak at these
sample sizes, so it reported a finite, resolvable-looking MDE for
buckets (e.g. one with only two nonzero differences) where the test
cannot reject at ANY effect size. The exact feasibility bound below
replaces that check with arithmetic that cannot make this mistake.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sp_stats

_MDE_TOL = 1e-9  # matches gate/stats.py's sign-flip comparison tolerance


@dataclass(frozen=True)
class PowerResult:
    mde: float
    n_star: float
    n_nonzero: int
    structurally_underpowered: bool


def min_achievable_sign_flip_p(n_nonzero: int) -> float:
    """The smallest one-sided sign-flip p-value achievable with
    `n_nonzero` nonzero paired differences (PLAN.md Section 6.4): a
    difference that is exactly 0 is unchanged by any sign flip, so it
    never separates the observed statistic from any permuted one, and
    only the nonzero differences carry evidence. Among 2**n_nonzero
    equally likely sign patterns for those nonzero differences, exactly
    one (flip them all negative, if the observed differences are all
    negative) is at least as extreme as the fully-negative observed
    arrangement, giving a smallest achievable p of 2**-n_nonzero.
    """
    if n_nonzero < 0:
        raise ValueError(f"min_achievable_sign_flip_p requires n_nonzero >= 0, got {n_nonzero}")
    if n_nonzero == 0:
        return 1.0
    return 2.0**-n_nonzero


def mde_normal_approx(
    n: int, sigma: float, alpha_corrected: float, power_target: float
) -> float:
    """Closed-form one-sample one-sided power formula:

    Power(Delta; n, sigma, alpha_c) = Phi(Delta*sqrt(n)/sigma - z_(1-alpha_c))

    Solving for Delta at Power = power_target:

    MDE = sigma / sqrt(n) * (z_(1-alpha_c) + z_(power_target))
    """
    if n < 2:
        return float("nan")
    z_alpha = sp_stats.norm.ppf(1.0 - alpha_corrected)
    z_power = sp_stats.norm.ppf(power_target)
    return float(sigma / math.sqrt(n) * (z_alpha + z_power))


def n_star_normal_approx(
    sigma: float, delta: float, alpha_corrected: float, power_target: float
) -> float:
    """Approximate sample size n* such that Power(delta; n*, sigma,
    alpha_c) >= power_target, from inverting the same closed-form
    formula as mde_normal_approx -- the sample size to DETECT a
    delta-sized regression at the target power, not a sample size that
    "certifies" non-inferiority. Returns the ceiling, floored at 1
    scenario (a formula result of 0 -- e.g. sigma == 0, meaning any
    nonzero shift is detected with certainty -- still means "at least
    one scenario needed", not zero)."""
    if delta <= 0:
        raise ValueError(f"n_star_normal_approx requires delta > 0, got {delta}")
    z_alpha = sp_stats.norm.ppf(1.0 - alpha_corrected)
    z_power = sp_stats.norm.ppf(power_target)
    raw = (sigma * (z_alpha + z_power) / delta) ** 2
    return float(max(1, math.ceil(raw))) if math.isfinite(raw) else float("inf")


def compute_power_report(
    d: np.ndarray,
    *,
    alpha_corrected: float,
    power_target: float,
    delta: float,
    underpowered_mde_factor: float,
) -> PowerResult:
    """The full per-group power report used by decisions.py: the
    closed-form MDE, an exact feasibility check, the
    structurally-underpowered flag, and (only when that flag is set)
    the inverted n*.

    A group is structurally underpowered either because its MDE is
    large relative to the non-inferiority margin, or because it fails
    the exact feasibility bound outright (the sign-flip test cannot
    reject at any effect size given how few of its differences are
    nonzero) -- the second condition catches tie-dominated groups a
    mean-based formula alone would misreport as merely "large MDE"
    rather than "cannot resolve at all".
    """
    d = np.asarray(d, dtype=float)
    n = d.shape[0]
    sigma = float(np.std(d, ddof=1)) if n >= 2 else float("nan")
    n_nonzero = int(np.sum(np.abs(d) > _MDE_TOL))

    feasible = min_achievable_sign_flip_p(n_nonzero) <= alpha_corrected
    if not feasible:
        mde = float("inf")
        structurally_underpowered = True
    else:
        mde = mde_normal_approx(n, sigma, alpha_corrected, power_target)
        structurally_underpowered = bool(
            not math.isnan(mde) and mde > underpowered_mde_factor * delta
        )

    n_star = (
        n_star_normal_approx(sigma, delta, alpha_corrected, power_target)
        if structurally_underpowered
        else float("nan")
    )
    return PowerResult(
        mde=mde,
        n_star=n_star,
        n_nonzero=n_nonzero,
        structurally_underpowered=structurally_underpowered,
    )
