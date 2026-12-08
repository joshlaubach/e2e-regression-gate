"""Power/MDE honesty (PLAN.md Section 6.4): for each group, the minimum
detectable effect (MDE) at `power_target` power at the group's actual n
and empirical spread, an exact feasibility check, and (when the group
cannot really resolve a delta-sized regression) the inverted n* needed to.

Two different things are reported here, and they answer different
questions (audit finding, 2026-12-01):

* The MDE is the smallest true difference, in either direction, that
  the Bonferroni-level two-sided interval would separate from zero with
  `power_target` probability at the group's n and observed spread. It
  uses the (1 - alpha_c/2) tail of that interval and, at small n, a
  Student-t quantile with n-1 degrees of freedom (the normal quantile
  understated the MDE by ~12% at n=15). n* is the smallest n whose MDE
  is at most delta, so the two are one formula read in two directions.
  The verdict compares the interval with -delta, not 0 (see
  decisions.decide_zone), but the same arithmetic applies: when the true
  difference is 0, MDE <= delta is the condition for reaching PASS with
  `power_target` probability (ignoring n_pass_min), and a true
  regression of size D reaches FAIL with that probability only if
  D >= delta + MDE. The formula treats the interval as a t interval; the
  percentile bootstrap is narrower at small n, so these are planning
  estimates.
* The feasibility check is about the sign-flip permutation test, which
  is a diagnostic and not the verdict rule. `structurally_underpowered`
  therefore does NOT mean the verdict can never be FAIL: a tight, clearly
  negative group can FAIL at n=5 even though the sign-flip test could
  never reject there.

The MDE is a single closed-form number (a standard one-sample power
formula using an approximation to the sampling distribution of the
*mean* of the differences: weaker than assuming the individual RFS
scores are normal, and it improves with n via the central limit theorem).
This closed form is checked against a brute-force simulation of the CI
rule, kept in tests/test_gate_stats.py as a calibration check rather
than shipped here. At small n the percentile bootstrap CI is narrower
than the t-based interval the formula assumes, so the formula is
conservative there (the simulation reaches higher power at the formula's
MDE than the 80% target).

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
_N_STAR_CEILING = 1e12  # a sample size beyond this is reported as inf
_N_STAR_MAX_STEPS = 10_000  # bound on the t-quantile settling loops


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
    """Closed-form power formula for the gate's CI rule (a two-sided
    interval at level 1 - alpha_c that must exclude 0):

    Power(Delta; n, sigma, alpha_c) ~= Phi(Delta*sqrt(n)/sigma - t_(1-alpha_c/2, n-1))

    Solving for Delta at Power = power_target:

    MDE = sigma / sqrt(n) * (t_(1-alpha_c/2, n-1) + z_(power_target))

    The Student-t quantile carries the small-n inflation of the critical
    value; the power term stays normal (a non-central t would be exact but
    is not worth the complexity at this level of approximation).
    """
    if n < 2:
        return float("nan")
    t_alpha = sp_stats.t.ppf(1.0 - alpha_corrected / 2.0, n - 1)
    z_power = sp_stats.norm.ppf(power_target)
    return float(sigma / math.sqrt(n) * (t_alpha + z_power))


def n_star_normal_approx(
    sigma: float, delta: float, alpha_corrected: float, power_target: float
) -> float:
    """Smallest sample size n* with mde_normal_approx(n*, sigma, alpha_c,
    power_target) <= delta: the same formula as the MDE read in the other
    direction (so it carries the same t quantile). It is the sample size
    to DETECT a delta-sized regression against zero at the target power,
    not a sample size that "certifies" PASS or FAIL against the margin.
    Floored at 1 scenario (sigma == 0 means any nonzero shift is detected
    with certainty, which still needs at least one scenario)."""
    if delta <= 0:
        raise ValueError(f"n_star_normal_approx requires delta > 0, got {delta}")
    if not math.isfinite(sigma):
        return float("inf")
    if sigma == 0:
        return 1.0
    z_alpha = sp_stats.norm.ppf(1.0 - alpha_corrected / 2.0)
    z_power = sp_stats.norm.ppf(power_target)
    # Large-n (normal) answer. Overflowing floats, an infinite z (a power
    # target of exactly 0 or 1) or an answer beyond what any real dataset
    # could supply all mean "not achievable": report inf, never raise (this
    # runs for every underpowered group, and one bad group must not abort a
    # whole gate run).
    with np.errstate(over="ignore", invalid="ignore"):
        raw = float((sigma * (z_alpha + z_power) / delta) ** 2)
    if not math.isfinite(raw) or raw > _N_STAR_CEILING:
        return float("inf")
    # Settle on the exact smallest n under the t quantile, which is a little
    # larger than the normal answer. Both loops are bounded so float
    # rounding can never keep one spinning.
    n = max(2, math.ceil(raw))
    for _ in range(_N_STAR_MAX_STEPS):
        if mde_normal_approx(n, sigma, alpha_corrected, power_target) <= delta:
            break
        n += 1
    for _ in range(_N_STAR_MAX_STEPS):
        if n <= 2 or mde_normal_approx(n - 1, sigma, alpha_corrected, power_target) > delta:
            break
        n -= 1
    return float(n)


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
    nonzero). The second condition catches tie-dominated groups a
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
