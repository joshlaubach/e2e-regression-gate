"""Core statistical primitives for the regression gate (PLAN.md Section
6.2): the percentile bootstrap CI on a paired-difference mean, and the
exact/Monte Carlo one-sided sign-flip permutation test.

This module has no notion of "groups", "verdicts", or "GateConfig":
decisions.py composes these primitives into the per-group pipeline.
Keeping this layer config-agnostic makes each primitive directly
unit-testable on its own (PLAN.md Section 6.7 tests 2 and 3 exercise
these functions without touching decisions.py at all).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np

_TOL = 1e-9  # floating-point slack for "<=" comparisons against the observed mean


@dataclass(frozen=True)
class CiResult:
    lo: float
    hi: float
    degenerate: bool


def percentile_mean_ci(
    d: np.ndarray,
    confidence_level: float,
    n_resamples: int,
    rng: np.random.Generator,
) -> CiResult:
    """Percentile bootstrap CI on the mean of `d` (PLAN.md Section 6.2):
    resample `d` with replacement `n_resamples` times, recompute the
    mean each time, and read the interval off the two symmetric tail
    quantiles of that resampled-mean distribution. No bias-correction or
    acceleration term. The percentile interval is the simplest tool
    that makes no normality assumption, which matters here because RFS
    is bounded and lumpy (mass at the floor and at 10) and n is small.

    On constant `d` (every resample mean equals the observed value, e.g.
    the A/A placebo where both arms are identical) the interval
    collapses to a single point by construction, not as a special case:
    `np.quantile` on a constant array returns that constant at every
    quantile, so `lo == hi == observed mean` falls out of the same code
    path used for every other input.
    """
    d = np.asarray(d, dtype=float)
    n = d.shape[0]
    if n < 2:
        raise ValueError(f"percentile_mean_ci requires at least 2 observations, got {n}")

    idx = rng.integers(0, n, size=(n_resamples, n))
    resample_means = d[idx].mean(axis=1)

    alpha = 1.0 - confidence_level
    lo = float(np.quantile(resample_means, alpha / 2.0))
    hi = float(np.quantile(resample_means, 1.0 - alpha / 2.0))
    return CiResult(lo=lo, hi=hi, degenerate=(lo == hi))


def enumerate_sign_patterns(n: int) -> np.ndarray:
    """All 2**n sign patterns in {-1, +1}^n, shape (2**n, n).

    Exposed as its own function (rather than inlined into the
    permutation test) so a test can assert the enumeration count is
    exactly 2**n directly from this function's output shape (PLAN.md
    Section 6.7 test 3), independent of whatever the p-value comes out to.
    """
    if n < 1:
        raise ValueError(f"enumerate_sign_patterns requires n >= 1, got {n}")
    return np.array(list(product((1, -1), repeat=n)), dtype=np.int8)


@dataclass(frozen=True)
class PermutationResult:
    p_value: float
    method: str  # "exact" or "monte_carlo"
    n_patterns: int


def sign_flip_permutation_test(
    d: np.ndarray,
    *,
    exact_max_n: int,
    mc_draws: int,
    rng: Optional[np.random.Generator] = None,
) -> PermutationResult:
    """One-sided sign-flip permutation test (PLAN.md Section 6.2). H0: the
    paired differences are symmetric about 0; H1: they are shifted toward
    negative values. It tests symmetry about zero, not the non-inferiority
    margin, so it is a diagnostic, not the verdict:

        p = 2**-n * sum_eps 1[mean(eps * d) <= mean(d)_observed]

    The null is that each difference is equally likely to be +d or -d
    (symmetry around 0), so every one of the 2**n sign flips of the
    observed differences is an equally likely outcome under H0; the
    p-value is the fraction of those flips at least as extreme as what
    was actually observed.

    Full enumeration (exactly 2**n patterns) for n <= exact_max_n;
    Monte Carlo with `mc_draws` random sign-flip draws otherwise, using
    the (b + 1) / (B + 1) form: the observed arrangement (all signs +1)
    is itself one admissible sign assignment under the null, so it
    counts itself in both the numerator and denominator. This mirrors
    the exact test, where the identity pattern always contributes
    2**-n to the sum, and it guarantees the reported p-value is never
    an impossible exact 0.
    """
    d = np.asarray(d, dtype=float)
    n = d.shape[0]
    if n < 1:
        raise ValueError("sign_flip_permutation_test requires at least 1 observation")
    obs = float(np.mean(d))

    if n <= exact_max_n:
        signs = enumerate_sign_patterns(n)
        means = (signs.astype(float) @ d) / n
        p = float(np.mean(means <= obs + _TOL))
        return PermutationResult(p_value=p, method="exact", n_patterns=signs.shape[0])

    if rng is None:
        raise ValueError(
            "rng is required for Monte Carlo sign-flip permutation (n > exact_max_n)"
        )
    signs = rng.integers(0, 2, size=(mc_draws, n)) * 2 - 1
    means = (signs.astype(float) @ d) / n
    extreme = int(np.sum(means <= obs + _TOL))
    p = (extreme + 1) / (mc_draws + 1)
    return PermutationResult(p_value=p, method="monte_carlo", n_patterns=mc_draws)
