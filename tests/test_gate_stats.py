"""Tests for the regression gate's statistics (PLAN.md Section 6.2-6.7).

All fixtures here are synthetic or hand-built numpy arrays; nothing in
this file touches real Waymo data. Every randomized check (bootstrap,
permutation Monte Carlo) threads an explicit numpy Generator/seed, so
re-running this file always produces the same pass/fail outcome.

Two runtime notes that shape how these tests are written:

- Several categories (Type-I calibration, the placebo jitter check) run
  the *entire* gate pipeline hundreds of times to estimate a rate. For
  those, `_fast_config()` shrinks bootstrap_resamples/permutation_mc_draws
  well below configs/gate.yaml's production values (10000/20000), which
  is necessary to keep the suite's runtime in the tens-of-seconds range
  rather than many minutes; it does not change the thing being measured
  (the verdict, which depends only on the CI and the permutation test).
  Power/MDE is closed-form arithmetic (PLAN.md D16), so it no longer
  needs a similar escape hatch. The golden end-to-end test (category 9)
  is the one place the real configs/gate.yaml is exercised as-is.
- Monte Carlo checks (calibration, coverage, placebo jitter) assert
  against a binomial-normal tolerance band around the target rate, or
  against a floor well below the honestly-measured coverage (see
  category 2), rather than a bare "<=" against the nominal value, so
  they do not flake under ordinary sampling noise and do not pretend a
  known, reported small-sample shortfall does not exist.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp_stats

from e2egate.data import taxonomy
from e2egate.eval import buckets, scoring
from e2egate.gate import adjust as gate_adjust
from e2egate.gate import config as gate_config
from e2egate.gate import decisions
from e2egate.gate import power as gate_power
from e2egate.gate import stats as gate_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_YAML = REPO_ROOT / "configs" / "gate.yaml"


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------


def _load_config(**overrides) -> gate_config.GateConfig:
    """configs/gate.yaml with the PASS sample-size floor switched off by
    default: most tests here probe the statistical machinery on hand-sized
    groups (n = 5 to 30) and would otherwise be unable to see a PASS. Tests
    of the floor itself pass n_pass_min explicitly, and
    test_gate_yaml_sets_a_substantial_n_pass_min pins the shipped value."""
    cfg = dataclasses.replace(gate_config.load_gate_config(GATE_YAML), n_pass_min=0)
    return dataclasses.replace(cfg, **overrides) if overrides else cfg


def _fast_config(**overrides) -> gate_config.GateConfig:
    """GateConfig with much smaller bootstrap/permutation budgets, for
    tests that rerun the whole pipeline hundreds of times (see module
    docstring)."""
    cfg = _load_config(bootstrap_resamples=1500, permutation_mc_draws=2000)
    return dataclasses.replace(cfg, **overrides) if overrides else cfg


def _scored_df(scenario_ids, model_id, clusters, rfs_values, failure_flags=None) -> pd.DataFrame:
    n = len(scenario_ids)
    if failure_flags is None:
        failure_flags = [False] * n
    df = pd.DataFrame(
        {
            "scenario_id": list(scenario_ids),
            "model_id": model_id,
            "cluster": list(clusters),
            "rfs": np.asarray(rfs_values, dtype=float),
            "is_fully_within_trust_region": [True] * n,
            "failure_flag": list(failure_flags),
        }
    )
    return df[list(scoring.SCORED_COLUMNS)]


def _paired_df_from_d(d, cluster="Others", control_base=7.0):
    """Build a (control_df, treatment_df) pair whose paired difference
    is exactly `d` (up to the [4, 10] RFS clip), for tests that want to
    hand-craft d directly rather than go through a realistic RFS-like
    generator."""
    d = np.asarray(d, dtype=float)
    n = d.shape[0]
    sids = [f"s{i}" for i in range(n)]
    cl = [cluster] * n
    rfs_control = np.full(n, control_base)
    rfs_treatment = np.clip(rfs_control + d, 4.0, 10.0)
    return (
        _scored_df(sids, "champ", cl, rfs_control),
        _scored_df(sids, "cand", cl, rfs_treatment),
    )


def _bounded_lumpy_sample(rng: np.random.Generator, n: int, lo=-1.0, hi=1.0, edge_prob=0.15):
    """A symmetric-around-zero, bounded, lumpy sample: mass at `lo` and
    `hi` (equal probability each), uniform in between. True mean is
    exactly 0 by construction regardless of n or edge_prob, which makes
    it usable as a ground truth in CI-coverage checks. Shape mimics
    RFS's floor/ceiling lumps (PLAN.md Section 1) without needing real
    RFS values."""
    u = rng.random(n)
    values = rng.uniform(lo, hi, n)
    values = np.where(u < edge_prob, lo, values)
    values = np.where(u > 1.0 - edge_prob, hi, values)
    return values


def _rfs_like(rng: np.random.Generator, n: int, floor_prob=0.15, ceil_prob=0.10):
    """A single-arm RFS-like draw in [4, 10]: mass at the 4.0 floor and
    the 10.0 ceiling, uniform in between (PLAN.md Section 1: RFS is
    "flat inside the trust region and decaying exponentially outside,
    with a hard floor", and separately known to pile up at 10 for
    near-perfect predictions)."""
    u = rng.random(n)
    values = rng.uniform(4.0, 10.0, n)
    values = np.where(u < floor_prob, 4.0, values)
    values = np.where(u > 1.0 - ceil_prob, 10.0, values)
    return values


def _cluster_assignment(counts: dict) -> tuple[list, list]:
    sids, cl = [], []
    for c in taxonomy.CLUSTERS:
        n = counts.get(c, 0)
        for i in range(n):
            sids.append(f"{c}-{i:04d}")
            cl.append(c)
    return sids, cl


def _binomial_margin(p: float, n_reps: int, z: float = 2.5) -> float:
    """A one-sided-ish normal-approximation margin around a target rate
    `p` from `n_reps` Bernoulli trials, used to keep Monte Carlo
    assertions from flaking under ordinary sampling noise."""
    return z * math.sqrt(p * (1.0 - p) / n_reps)


# ---------------------------------------------------------------------------
# 1. Type-I calibration
# ---------------------------------------------------------------------------


def test_type1_calibration_family_wise_fail_rate_within_alpha():
    """Both arms drawn i.i.d. from the same RFS-like distribution: the
    true effect is exactly 0 in every group by construction (the
    difference of two i.i.d. draws is symmetric around 0). Bonferroni
    guarantees the *family-wise* probability of any FAIL across the 12
    groups is <= alpha under this null; check that empirically."""
    cfg = _fast_config()
    rng = np.random.default_rng(20260701)
    counts = {c: 18 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    n_reps = 300

    any_fail = 0
    for rep in range(n_reps):
        rfs_control = _rfs_like(rng, len(sids))
        rfs_treatment = _rfs_like(rng, len(sids))
        control_df = _scored_df(sids, "champ", cl, rfs_control)
        treatment_df = _scored_df(sids, "cand", cl, rfs_treatment)
        result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=rep)
        if (result.table["verdict"] == decisions.FAIL).any():
            any_fail += 1

    fwer_hat = any_fail / n_reps
    margin = _binomial_margin(cfg.alpha, n_reps)
    assert fwer_hat <= cfg.alpha + margin, (
        f"empirical family-wise FAIL rate {fwer_hat:.4f} exceeds alpha "
        f"{cfg.alpha} + Monte Carlo margin {margin:.4f} over {n_reps} null-world replicates"
    )


def test_type1_calibration_boundary_null_fail_side_only():
    """Boundary-null variant: the true mean sits exactly at the
    non-inferiority margin (-delta), not at 0. This is the case where
    the decision rule is most sensitive, and where percentile-bootstrap
    undercoverage (category 2) could plausibly show up as an inflated
    FAIL rate. Only the FAIL side is asserted against a calibration
    target: the PASS side is knowingly optimistic for small, skewed
    buckets (the write-up says so honestly), so it is recorded, not
    asserted, here."""
    cfg = _fast_config()
    rng = np.random.default_rng(20260702)
    counts = {c: 18 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    n_reps = 300
    delta = cfg.delta_rfs

    any_fail = 0
    any_pass = 0
    for rep in range(n_reps):
        rfs_control = _rfs_like(rng, len(sids))
        shift = _bounded_lumpy_sample(rng, len(sids), lo=-0.05, hi=0.05, edge_prob=0.15)
        rfs_treatment = np.clip(rfs_control - delta + shift, 4.0, 10.0)
        control_df = _scored_df(sids, "champ", cl, rfs_control)
        treatment_df = _scored_df(sids, "cand", cl, rfs_treatment)
        result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=rep)
        if (result.table["verdict"] == decisions.FAIL).any():
            any_fail += 1
        if (result.table["verdict"] == decisions.PASS).any():
            any_pass += 1

    fwer_hat = any_fail / n_reps
    margin = _binomial_margin(cfg.alpha, n_reps)
    assert fwer_hat <= cfg.alpha + margin, (
        f"boundary-null (true mean == -delta) empirical family-wise FAIL rate "
        f"{fwer_hat:.4f} exceeds alpha {cfg.alpha} + margin {margin:.4f} over "
        f"{n_reps} replicates. At the margin itself, a FAIL is a false alarm"
    )
    # Recorded, not asserted: PASS-side behavior at the exact boundary is
    # not part of the calibration contract (see docstring).
    _ = fwer_hat, any_pass


# ---------------------------------------------------------------------------
# 2. CI coverage
# ---------------------------------------------------------------------------

# Coverage floors are set well below what this implementation actually
# measures, not at the nominal confidence level. Percentile-bootstrap
# coverage on bounded, skewed, small-n data does not reliably hit its
# nominal target at the tight Bonferroni-adjusted level. That gap is a
# known, measured, honestly-reported property of this design (PLAN.md
# Section 6.6), not a bug. These floors exist to catch an actual
# regression (e.g. a broken resampling loop collapsing coverage far
# below the honest baseline), not to assert nominal coverage was hit.
_COVERAGE_FLOOR_95 = {5: 0.75, 15: 0.85, 120: 0.90}
_COVERAGE_FLOOR_BONFERRONI = {5: 0.55, 15: 0.75, 120: 0.85}
_LEVEL_SEED_OFFSET = {"95pct": 0, "bonferroni": 5000}


@pytest.mark.parametrize(
    "level_name,confidence_level,floor_table",
    [("95pct", 0.95, _COVERAGE_FLOOR_95), ("bonferroni", 1.0 - 0.05 / 12, _COVERAGE_FLOOR_BONFERRONI)],
)
@pytest.mark.parametrize("n", [5, 15, 120])
def test_percentile_ci_coverage_floor(n, level_name, confidence_level, floor_table):
    rng = np.random.default_rng(3000 + n + _LEVEL_SEED_OFFSET[level_name])
    true_shift = -0.2
    n_reps = 1000

    covered = 0
    for _ in range(n_reps):
        d = _bounded_lumpy_sample(rng, n) + true_shift
        ci = gate_stats.percentile_mean_ci(d, confidence_level, 1500, rng)
        if ci.lo <= true_shift <= ci.hi:
            covered += 1

    coverage_hat = covered / n_reps
    floor = floor_table[n]
    assert coverage_hat >= floor, (
        f"n={n} level={level_name}: empirical coverage {coverage_hat:.3f} fell "
        f"below the floor {floor} (nominal target {confidence_level:.4f}) over "
        f"{n_reps} replicates. This usually means a real regression, not just "
        "small-sample noise"
    )


# ---------------------------------------------------------------------------
# 3. Exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 14])
def test_enumerate_sign_patterns_count_is_exactly_2_pow_n(n):
    patterns = gate_stats.enumerate_sign_patterns(n)
    assert patterns.shape == (2**n, n)
    assert set(np.unique(patterns)) <= {1, -1}


@pytest.mark.parametrize("n", [4, 8, 12, 14])
def test_exact_permutation_p_matches_monte_carlo_p(n):
    rng_data = np.random.default_rng(400 + n)
    d = _bounded_lumpy_sample(rng_data, n) - 0.15

    exact = gate_stats.sign_flip_permutation_test(d, exact_max_n=14, mc_draws=20000, rng=np.random.default_rng(1))
    assert exact.method == "exact"
    assert exact.n_patterns == 2**n

    mc = gate_stats.sign_flip_permutation_test(d, exact_max_n=0, mc_draws=20000, rng=np.random.default_rng(2))
    assert mc.method == "monte_carlo"
    assert mc.n_patterns == 20000

    assert abs(exact.p_value - mc.p_value) < 0.015, (
        f"n={n}: exact p={exact.p_value:.4f} vs monte carlo p={mc.p_value:.4f}"
    )


def test_monte_carlo_permutation_used_above_exact_max_n():
    rng_data = np.random.default_rng(55)
    d = _bounded_lumpy_sample(rng_data, 20) - 0.1
    result = gate_stats.sign_flip_permutation_test(d, exact_max_n=14, mc_draws=5000, rng=np.random.default_rng(1))
    assert result.method == "monte_carlo"
    assert result.n_patterns == 5000


# ---------------------------------------------------------------------------
# 4. Correction correctness
# ---------------------------------------------------------------------------


def test_bonferroni_ci_strictly_wider_than_unadjusted_ci():
    rng_data = np.random.default_rng(600)
    d = _bounded_lumpy_sample(rng_data, 40) - 0.2
    seed = 42

    unadj = gate_stats.percentile_mean_ci(d, 0.95, 2000, np.random.default_rng(seed))
    bonf = gate_stats.percentile_mean_ci(d, 1.0 - 0.05 / 12, 2000, np.random.default_rng(seed))

    assert (bonf.hi - bonf.lo) > (unadj.hi - unadj.lo)
    # a wider simultaneous interval must not be narrower on either side
    assert bonf.lo <= unadj.lo
    assert bonf.hi >= unadj.hi


def test_bonferroni_level_plumbing_matches_hand_computed_alpha_over_m():
    """decisions.py computes the Bonferroni CI at 1 - alpha/m with m=12
    fixed (PLAN.md Section 6.2); confirm that literal arithmetic end to
    end by comparing against a CI built with the level hand-computed
    outside decisions.py entirely."""
    rng_data = np.random.default_rng(601)
    d = _bounded_lumpy_sample(rng_data, 20) - 0.1
    alpha, m = 0.05, 12
    hand_level = 1.0 - alpha / m
    assert hand_level == pytest.approx(0.995833333, abs=1e-9)

    seed = 7
    via_hand_level = gate_stats.percentile_mean_ci(d, hand_level, 2000, np.random.default_rng(seed))
    via_formula = gate_stats.percentile_mean_ci(d, 1.0 - alpha / m, 2000, np.random.default_rng(seed))
    assert via_hand_level.lo == via_formula.lo
    assert via_hand_level.hi == via_formula.hi


# ---------------------------------------------------------------------------
# 5. Decision-zone truth table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lo,hi,delta,expected_verdict,expected_annotation",
    [
        (-0.10, 0.10, 0.25, decisions.PASS, None),
        (-0.20, -0.05, 0.25, decisions.PASS, decisions.ANNOTATION_SUBMARGIN),
        (-0.25, -0.25, 0.25, decisions.INCONCLUSIVE, None),  # exactly on the -delta boundary
        (-0.50, -0.30, 0.25, decisions.FAIL, None),
        (-0.40, -0.10, 0.25, decisions.INCONCLUSIVE, None),  # straddles -delta
        (0.00, 0.20, 0.25, decisions.PASS, None),
        (-0.01, 0.00, 0.25, decisions.PASS, None),  # hi == 0 exactly: not "< 0", no annotation
        (-0.20, -0.001, 0.25, decisions.PASS, decisions.ANNOTATION_SUBMARGIN),
        (-0.25 - 1e-9, -0.26, 0.25, decisions.FAIL, None),  # just past the -delta boundary
    ],
)
def test_decide_zone_truth_table(lo, hi, delta, expected_verdict, expected_annotation):
    verdict, annotation = decisions.decide_zone(lo, hi, delta)
    assert verdict == expected_verdict
    assert annotation == expected_annotation


@pytest.mark.parametrize("sample_size", range(2, 18))
@pytest.mark.parametrize("delta", [0.1, 0.3, 0.7])
def test_decide_zone_is_stable_when_mean_sits_exactly_on_the_margin(sample_size, delta):
    """A constant difference of exactly -delta is on the margin: the only
    defensible verdict is INCONCLUSIVE. np.mean of n copies of -delta
    returns values 1 ulp either side of -delta depending on n, so a bare
    `lo > -delta` / `hi < -delta` comparison flips between PASS and FAIL
    on floating-point noise (audit finding: n=3 gave FAIL and n=7 gave
    PASS for delta=0.1)."""
    d = np.full(sample_size, -delta)
    ci = gate_stats.percentile_mean_ci(d, 0.99, 50, np.random.default_rng(0))
    verdict, annotation = decisions.decide_zone(ci.lo, ci.hi, delta)
    assert verdict == decisions.INCONCLUSIVE
    assert annotation is None
    # Same answer when the sample-size floor is in play: a bound on the margin
    # is neither a PASS nor the floor's INCONCLUSIVE-with-annotation.
    assert decisions.decide_zone(ci.lo, ci.hi, delta, n=sample_size, n_pass_min=60) == (
        decisions.INCONCLUSIVE,
        None,
    )


# ---------------------------------------------------------------------------
# 5b. A PASS needs a minimum sample size (audit batch B)
#
# PASS is the safety claim ("provably no worse than -delta"). On realistic
# paired differences (a mass at 0, a few +/-3 parse-failure transitions) with
# the true mean exactly on the margin, a percentile bootstrap CI at the
# Bonferroni level produces a false PASS far above its nominal 0.2% at small
# n: about 29% at n=5, 15% at n=10, 9.5% at n=15, 3% at n=30, 0.8% at n=60 and
# 0.6% at n=120 (40-seed averages; bootstrap-t, BCa and a Student-t interval
# were compared and none controls it at small n either). The floor removes
# the worst of it but not all: even at n=60 the rate is ~4x nominal. The gate
# therefore refuses to PASS a group smaller than gate.yaml's n_pass_min; such
# a group is INCONCLUSIVE. FAIL is unaffected: a false FAIL stays around
# 0.3% (below 1%) at every n tried.
# ---------------------------------------------------------------------------


def test_decide_zone_refuses_pass_below_n_pass_min():
    verdict, annotation = decisions.decide_zone(-0.05, 0.10, 0.25, n=20, n_pass_min=60)
    assert verdict == decisions.INCONCLUSIVE
    assert annotation == decisions.ANNOTATION_PASS_N_TOO_SMALL


def test_decide_zone_allows_pass_at_and_above_n_pass_min():
    for n in (60, 61, 479):
        verdict, annotation = decisions.decide_zone(-0.05, 0.10, 0.25, n=n, n_pass_min=60)
        assert verdict == decisions.PASS, n
        assert annotation is None


def test_n_pass_min_never_blocks_a_fail():
    verdict, annotation = decisions.decide_zone(-0.50, -0.30, 0.25, n=8, n_pass_min=60)
    assert verdict == decisions.FAIL
    assert annotation is None


def test_n_pass_min_does_not_touch_an_inconclusive_verdict():
    verdict, annotation = decisions.decide_zone(-0.40, -0.10, 0.25, n=8, n_pass_min=60)
    assert verdict == decisions.INCONCLUSIVE
    assert annotation is None  # not the n-floor annotation: it would not have passed anyway


def test_decide_zone_without_n_keeps_the_original_behaviour():
    """Backward compatible: callers that do not pass n get no floor."""
    assert decisions.decide_zone(-0.05, 0.10, 0.25) == (decisions.PASS, None)


def test_gate_yaml_sets_a_substantial_n_pass_min():
    cfg = gate_config.load_gate_config(GATE_YAML)
    assert cfg.n_pass_min >= 60, (
        "n_pass_min is the sample size below which a PASS is not certifiable; "
        "the boundary false-PASS rate at n=30 is still ~13x nominal"
    )


def test_run_gate_does_not_pass_a_small_group_even_with_a_clean_ci():
    d = np.zeros(20)  # constant 0: CI [0, 0], clear of -delta
    control_df, treatment_df = _paired_df_from_d(d)
    floor_off = decisions.run_gate(control_df, treatment_df, _fast_config(n_pass_min=0))
    floor_on = decisions.run_gate(control_df, treatment_df, _fast_config(n_pass_min=60))
    sensitivity_cols = [c for c in floor_on.table.columns if c.startswith("verdict_delta_")]
    assert len(sensitivity_cols) == len(_fast_config().delta_sensitivity)
    for group in ("Others", buckets.OVERALL):
        row_off = floor_off.table.set_index("group").loc[group]
        row_on = floor_on.table.set_index("group").loc[group]
        assert row_off["verdict"] == decisions.PASS
        assert row_on["verdict"] == decisions.INCONCLUSIVE
        assert row_on["annotation"] == decisions.ANNOTATION_PASS_N_TOO_SMALL
        # The delta-sensitivity columns must honour the floor too, otherwise
        # the report would show PASS at a different margin for a group it
        # refuses to certify at the real one.
        for col in sensitivity_cols:
            assert row_off[col] == decisions.PASS, col
            assert row_on[col] == decisions.INCONCLUSIVE, col


def test_a_small_overall_group_cannot_produce_a_ship_recommendation():
    d = np.zeros(20)
    control_df, treatment_df = _paired_df_from_d(d)
    result = decisions.run_gate(
        control_df,
        treatment_df,
        _fast_config(n_pass_min=60, safety_critical_buckets=("Others",)),
    )
    assert result.ship_recommendation == decisions.HOLD


# A realistic paired-difference generator with a known true mean: 60% exactly
# 0 (both models agree), 4% +3 and 10% -3 (parse-failure transitions), the
# rest Gaussian with its mean solved so the overall mean is exactly `true_mean`.
_P_ZERO, _P_UP, _P_DOWN = 0.60, 0.04, 0.10


def _realistic_d(rng: np.random.Generator, n: int, true_mean: float) -> np.ndarray:
    p_gauss = 1.0 - _P_ZERO - _P_UP - _P_DOWN
    mu_gauss = (true_mean - (_P_UP * 3.0 - _P_DOWN * 3.0)) / p_gauss
    u = rng.random(n)
    d = rng.normal(mu_gauss, 0.5, n)
    d = np.where(u < _P_ZERO, 0.0, d)
    d = np.where((u >= _P_ZERO) & (u < _P_ZERO + _P_UP), 3.0, d)
    d = np.where((u >= _P_ZERO + _P_UP) & (u < _P_ZERO + _P_UP + _P_DOWN), -3.0, d)
    return d


def _boundary_error_rates(n: int, n_pass_min: int, reps: int, seed: int) -> tuple[float, float]:
    """(false PASS rate, false FAIL rate) when the true mean sits exactly on
    -delta, using the production Bonferroni level and decide_zone."""
    delta, m, alpha = 0.25, 12, 0.05
    rng = np.random.default_rng(seed)
    n_pass = n_fail = 0
    for _ in range(reps):
        d = _realistic_d(rng, n, true_mean=-delta)
        ci = gate_stats.percentile_mean_ci(d, 1.0 - alpha / m, 1000, rng)
        verdict, _ = decisions.decide_zone(ci.lo, ci.hi, delta, n=n, n_pass_min=n_pass_min)
        n_pass += verdict == decisions.PASS
        n_fail += verdict == decisions.FAIL
    return n_pass / reps, n_fail / reps


def test_realistic_boundary_generator_really_sits_on_the_margin():
    """The calibration tests below are only meaningful if the null is the
    boundary. (The earlier 'boundary null' in this file had mean -0.209 and
    sd 0.1 against a realistic sd of ~1.2.)"""
    d = _realistic_d(np.random.default_rng(0), 400_000, true_mean=-0.25)
    assert d.mean() == pytest.approx(-0.25, abs=0.01)
    assert 1.0 < d.std() < 1.4


def test_without_a_floor_false_pass_at_small_n_is_many_times_nominal():
    """Documents the hazard the floor exists for. If a better interval
    later brings this under ~4% the floor can be relaxed deliberately."""
    false_pass, _ = _boundary_error_rates(n=15, n_pass_min=0, reps=1500, seed=11)
    assert false_pass > 0.04  # measured ~9%; nominal one-sided is 0.2%


@pytest.mark.parametrize("n", [60, 120])
def test_boundary_error_rates_at_and_above_the_floor_are_bounded(n):
    false_pass, false_fail = _boundary_error_rates(n=n, n_pass_min=60, reps=2000, seed=100 + n)
    # Over 40 independent seeds the false-PASS rate at 2000 replicates averaged
    # 0.8% (SD 0.16%, max 1.25%) at n=60 and 0.6% (max 0.95%) at n=120, against
    # a nominal 0.2%; the false-FAIL rate averaged 0.3% (max 0.5%). The seeds
    # here are fixed, so the test is deterministic; the 1.5% bound sits about
    # 4 SD above the n=60 mean and still catches the interval or the decision
    # rule becoming anti-conservative by roughly 2x (a CI built at 98.75%
    # instead of 99.58% is the kind of regression it is meant to see).
    assert false_pass <= 0.015, f"false PASS {false_pass:.3%} at n={n}"
    assert false_fail <= 0.015, f"false FAIL {false_fail:.3%} at n={n}"


def test_no_group_below_the_floor_can_false_pass_at_all():
    false_pass, _ = _boundary_error_rates(n=15, n_pass_min=60, reps=500, seed=12)
    assert false_pass == 0.0


# ---------------------------------------------------------------------------
# 6. Adjustment sanity
# ---------------------------------------------------------------------------


def test_adjustment_prognostic_covariate_point_estimate_equals_mean_exactly():
    """Regression adjustment is fit on centered covariates, so its
    intercept is algebraically identical to plain mean(d) for this exact
    sample regardless of beta (adjust.py's module docstring has the
    identity). This holds on a single sample, not just in expectation
    across many, so one draw checks it exactly rather than needing many
    replicates and a loose statistical tolerance."""
    rng = np.random.default_rng(700)
    n = 40
    speed = rng.uniform(0.0, 20.0, n)
    routing = rng.choice(["GO_STRAIGHT", "GO_LEFT", "GO_RIGHT"], n)
    d = -0.15 + 0.08 * (speed - speed.mean()) + rng.normal(0.0, 0.15, n)
    cov = pd.DataFrame({"scenario_id": [f"s{i}" for i in range(n)], "ego_speed_mps": speed, "routing_command": routing})
    res = gate_adjust.covariate_adjusted_estimate(d, cov)
    assert res.available, res.reason
    assert res.mean_diff_adjusted == pytest.approx(np.mean(d), abs=1e-9)


def test_adjustment_prognostic_covariate_explains_material_variance():
    """With d genuinely correlated with speed, the covariates should
    explain a material share of the within-group variance
    (variance_explained_frac, an R-squared); repeated over many draws
    since this is a statistical claim about predictive power, not an
    algebraic identity."""
    rng = np.random.default_rng(701)
    n = 40
    n_reps = 60
    fracs = []
    for _ in range(n_reps):
        speed = rng.uniform(0.0, 20.0, n)
        routing = rng.choice(["GO_STRAIGHT", "GO_LEFT", "GO_RIGHT"], n)
        d = -0.15 + 0.08 * (speed - speed.mean()) + rng.normal(0.0, 0.15, n)
        cov = pd.DataFrame(
            {"scenario_id": [f"s{i}" for i in range(n)], "ego_speed_mps": speed, "routing_command": routing}
        )
        res = gate_adjust.covariate_adjusted_estimate(d, cov)
        assert res.available, res.reason
        fracs.append(res.variance_explained_frac)
    assert np.mean(fracs) > 0.5, (
        f"prognostic-covariate variance_explained_frac averaged {np.mean(fracs):.3f}, "
        "expected a material share of variance explained when speed strongly predicts d"
    )


def test_adjustment_pure_noise_covariate_explains_little_variance():
    """With d unrelated to speed/routing, the fitted R-squared should
    stay low on average: an uninformative covariate should not be
    reported as explaining variance it does not actually predict. Some
    upward bias from fitting a few extra parameters at modest n is
    expected (roughly p/(n-1) under a true null), which is why the
    threshold below is not exactly 0."""
    rng = np.random.default_rng(702)
    n = 30
    n_reps = 100
    fracs = []
    for _ in range(n_reps):
        speed = rng.uniform(0.0, 20.0, n)
        routing = rng.choice(["GO_STRAIGHT", "GO_LEFT", "GO_RIGHT"], n)
        d = rng.normal(0.0, 0.2, n)  # unrelated to speed/routing by construction
        cov = pd.DataFrame(
            {"scenario_id": [f"s{i}" for i in range(n)], "ego_speed_mps": speed, "routing_command": routing}
        )
        res = gate_adjust.covariate_adjusted_estimate(d, cov)
        assert res.available, res.reason
        fracs.append(res.variance_explained_frac)
    assert np.mean(fracs) < 0.25, (
        f"pure-noise-covariate variance_explained_frac averaged {np.mean(fracs):.3f}, "
        "expected this to stay low when speed/routing do not actually predict d"
    )


def test_adjustment_degenerate_covariates_reports_unavailable_not_crash():
    d = np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.0])
    cov = pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(6)],
            "ego_speed_mps": [5.0] * 6,
            "routing_command": ["GO_STRAIGHT"] * 6,
        }
    )
    res = gate_adjust.covariate_adjusted_estimate(d, cov)
    assert res.available is False
    assert math.isnan(res.mean_diff_adjusted)
    assert res.reason  # a human-readable explanation, not silence


# ---------------------------------------------------------------------------
# 7. Placebo / A-A
# ---------------------------------------------------------------------------


def test_placebo_identical_dataframes_all_pass_zero_width_ci_never_fail():
    cfg = _load_config()  # the real production config, run once
    rng = np.random.default_rng(800)
    counts = {c: 12 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    rfs = _rfs_like(rng, len(sids))
    control_df = _scored_df(sids, "champ", cl, rfs)
    treatment_df = _scored_df(sids, "cand", cl, rfs)

    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)

    assert not (result.table["verdict"] == decisions.FAIL).any()
    assert result.ship_recommendation != decisions.NO_SHIP

    tested = result.table[result.table["verdict"] != decisions.NO_TEST]
    assert (tested["verdict"] == decisions.PASS).all()
    assert (tested["mean_diff"] == 0.0).all()
    assert (tested["ci_lo"] == 0.0).all()
    assert (tested["ci_hi"] == 0.0).all()


def test_placebo_seed_jittered_replicates_stay_within_nominal_false_positive_rate():
    """Small independent noise added to each arm around a shared
    baseline, closer to what a literal repeated-inference A/A run
    looks like (PLAN.md Section 6.5) than test 1's fully independent
    redraw. True effect is still 0 in expectation."""
    cfg = _fast_config()
    rng = np.random.default_rng(801)
    counts = {c: 18 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    n_reps = 300

    any_fail = 0
    for rep in range(n_reps):
        baseline = _rfs_like(rng, len(sids))
        rfs_control = np.clip(baseline + rng.normal(0.0, 0.05, len(sids)), 4.0, 10.0)
        rfs_treatment = np.clip(baseline + rng.normal(0.0, 0.05, len(sids)), 4.0, 10.0)
        control_df = _scored_df(sids, "champ", cl, rfs_control)
        treatment_df = _scored_df(sids, "cand", cl, rfs_treatment)
        result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=rep)
        if (result.table["verdict"] == decisions.FAIL).any():
            any_fail += 1

    fwer_hat = any_fail / n_reps
    margin = _binomial_margin(cfg.alpha, n_reps)
    assert fwer_hat <= cfg.alpha + margin, (
        f"empirical family-wise FAIL rate {fwer_hat:.4f} on seed-jittered A/A replicates "
        f"exceeds alpha {cfg.alpha} + margin {margin:.4f}"
    )


# ---------------------------------------------------------------------------
# 8. Degenerate inputs
# ---------------------------------------------------------------------------


def test_degenerate_all_zero_d_is_pass_with_point_interval():
    cfg = _load_config()
    control_df, treatment_df = _paired_df_from_d(np.zeros(8))
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)
    row = result.table[result.table["group"] == "Others"].iloc[0]
    assert row["verdict"] == decisions.PASS
    assert row["ci_lo"] == 0.0
    assert row["ci_hi"] == 0.0
    assert row["n_nonzero"] == 0


def test_degenerate_all_tied_nonzero_d_is_a_real_verdict_not_a_crash():
    cfg = _load_config()
    control_df, treatment_df = _paired_df_from_d(np.full(6, -0.5))
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)
    row = result.table[result.table["group"] == "Others"].iloc[0]
    # constant d = -0.5 everywhere: degenerate point CI at -0.5, which is
    # entirely below -delta=-0.25, i.e. a real, provable regression.
    assert row["ci_lo"] == pytest.approx(-0.5)
    assert row["ci_hi"] == pytest.approx(-0.5)
    assert row["verdict"] == decisions.FAIL


def test_degenerate_n1_is_no_test():
    cfg = _load_config()
    control_df, treatment_df = _paired_df_from_d(np.array([-1.0]))
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)
    row = result.table[result.table["group"] == "Others"].iloc[0]
    assert row["n"] == 1
    assert row["verdict"] == decisions.NO_TEST


def test_degenerate_n4_is_no_test_since_below_n_min():
    cfg = _load_config()
    assert cfg.n_min == 5
    control_df, treatment_df = _paired_df_from_d(np.array([-0.1, 0.2, -0.3, 0.0]))
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)
    row = result.table[result.table["group"] == "Others"].iloc[0]
    assert row["n"] == 4
    assert row["verdict"] == decisions.NO_TEST
    assert not math.isnan(row["mean_diff"])  # descriptives are still reported


def test_degenerate_missing_model_rows_raises_actionable_error():
    control_df = _scored_df(["a", "b", "c"], "champ", ["Others"] * 3, [7.0, 8.0, 6.0])
    treatment_df = _scored_df(["a", "b"], "cand", ["Others"] * 2, [7.0, 8.0])
    with pytest.raises(ValueError, match="scenario_id"):
        decisions.compute_paired_diffs(control_df, treatment_df)


def test_degenerate_duplicate_scenario_id_raises():
    control_df = _scored_df(["a", "a"], "champ", ["Others"] * 2, [7.0, 8.0])
    treatment_df = _scored_df(["a", "a"], "cand", ["Others"] * 2, [7.0, 8.0])
    with pytest.raises(ValueError, match="duplicate"):
        decisions.compute_paired_diffs(control_df, treatment_df)


def test_degenerate_empty_group_is_no_test_with_zero_n():
    cfg = _load_config()
    # No Spotlight scenarios at all. This mirrors the real WOD-E2E val
    # split (PLAN.md D10: Spotlight has 0 scenarios there).
    control_df, treatment_df = _paired_df_from_d(np.array([0.1, -0.2, 0.0, 0.15, -0.05]))
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)
    row = result.table[result.table["group"] == "Spotlight"].iloc[0]
    assert row["n"] == 0
    assert row["verdict"] == decisions.NO_TEST
    assert math.isnan(row["mean_diff"])


def test_all_12_groups_always_present_in_group_order():
    cfg = _load_config()
    control_df, treatment_df = _paired_df_from_d(np.array([0.1, -0.2, 0.0, 0.15, -0.05]))
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)

    assert list(result.table["group"]) == list(buckets.GROUPS)
    assert len(result.table) == 12


# ---------------------------------------------------------------------------
# 9. Golden end-to-end
# ---------------------------------------------------------------------------


def _golden_dataset():
    rng = np.random.default_rng(20260705)
    counts = {
        "Construction": 3,  # below n_min: NO-TEST
        "Intersection": 8,
        "Pedestrians": 6,
        "Cyclists": 5,
        "Multi-Lane Maneuvers": 4,  # below n_min: NO-TEST
        "Single-Lane Maneuvers": 5,
        "Cut-ins": 3,  # below n_min: NO-TEST
        "Foreign Object Debris": 6,
        "Special Vehicles": 5,
        "Spotlight": 0,  # empty: NO-TEST (mirrors the real val split, PLAN.md D10)
        "Others": 5,
    }
    sids, cl = _cluster_assignment(counts)
    n = len(sids)
    rfs_control = _rfs_like(rng, n)
    rfs_treatment = np.clip(rfs_control + rng.normal(0.0, 0.15, n), 4.0, 10.0)
    # A deliberate, sizeable, low-noise regression injected only in
    # Pedestrians (a safety-critical bucket), so the golden table
    # exercises a clean FAIL zone and not just PASS/INCONCLUSIVE/NO-TEST.
    # Control is pinned well away from the RFS floor/ceiling so the
    # injected shift is not distorted by clipping.
    for i, c in enumerate(cl):
        if c == "Pedestrians":
            rfs_control[i] = 8.0
            rfs_treatment[i] = 8.0 - 1.0 + rng.normal(0.0, 0.05)
    control_df = _scored_df(sids, "champion", cl, rfs_control)
    treatment_df = _scored_df(sids, "candidate", cl, rfs_treatment)
    return control_df, treatment_df


_GOLDEN_EXPECTED = {
    "Overall": {"n": 50, "verdict": decisions.INCONCLUSIVE},
    "Construction": {"n": 3, "verdict": decisions.NO_TEST},
    "Intersection": {"n": 8, "verdict": decisions.PASS},
    "Pedestrians": {"n": 6, "verdict": decisions.FAIL},
    "Cyclists": {"n": 5, "verdict": decisions.INCONCLUSIVE},
    "Multi-Lane Maneuvers": {"n": 4, "verdict": decisions.NO_TEST},
    "Single-Lane Maneuvers": {"n": 5, "verdict": decisions.PASS},
    "Cut-ins": {"n": 3, "verdict": decisions.NO_TEST},
    "Foreign Object Debris": {"n": 6, "verdict": decisions.PASS},
    "Special Vehicles": {"n": 5, "verdict": decisions.PASS},
    "Spotlight": {"n": 0, "verdict": decisions.NO_TEST},
    "Others": {"n": 5, "verdict": decisions.PASS},
}

# mean_diff / CI bounds for the tested groups, hardcoded from one frozen
# run of the percentile-bootstrap pipeline (PLAN.md D16). These values
# were regenerated by actually running the pipeline once and reading
# off its output, not hand-computed. A looser tolerance (abs=1e-3) is
# used rather than bit-exact equality so this test survives incidental
# environment differences (numpy point-release changes) without being
# able to survive an actual change in the statistics.
_GOLDEN_EXPECTED_CI = {
    "Overall": (-0.285906, -0.006194),
    "Intersection": (-0.081240, 0.223447),
    "Pedestrians": (-1.055318, -0.933492),
    "Cyclists": (-0.266715, 0.303801),
    "Single-Lane Maneuvers": (-0.161434, 0.089131),
    "Foreign Object Debris": (-0.136331, 0.067546),
    "Special Vehicles": (-0.167309, 0.033076),
    "Others": (-0.235758, 0.077751),
}


def test_golden_end_to_end_frozen_dataset_matches_hardcoded_verdicts():
    """A regression test on the regression gate itself: this exact
    dataset + seed must always produce this exact verdict table. If a
    future refactor silently changes the math, this is what catches it.
    """
    cfg = _load_config()
    control_df, treatment_df = _golden_dataset()
    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=2026)

    assert list(result.table["group"]) == list(buckets.GROUPS)

    for group, expected in _GOLDEN_EXPECTED.items():
        row = result.table[result.table["group"] == group].iloc[0]
        assert row["n"] == expected["n"], f"{group}: n mismatch"
        assert row["verdict"] == expected["verdict"], (
            f"{group}: verdict mismatch, got {row['verdict']!r} expected {expected['verdict']!r}"
        )

    for group, (expected_lo, expected_hi) in _GOLDEN_EXPECTED_CI.items():
        row = result.table[result.table["group"] == group].iloc[0]
        assert row["ci_lo"] == pytest.approx(expected_lo, abs=1e-3), f"{group}: ci_lo mismatch"
        assert row["ci_hi"] == pytest.approx(expected_hi, abs=1e-3), f"{group}: ci_hi mismatch"

    # Pedestrians (safety-critical) FAILs outright -> NO-SHIP, regardless
    # of Overall's own (INCONCLUSIVE) verdict.
    assert result.ship_recommendation == decisions.NO_SHIP
    assert result.blocking_groups == ["Pedestrians"]


def test_golden_end_to_end_is_deterministic_across_repeated_runs():
    cfg = _load_config()
    control_df, treatment_df = _golden_dataset()
    result_a = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=2026)
    result_b = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=2026)
    pd.testing.assert_frame_equal(result_a.table, result_b.table)
    assert result_a.ship_recommendation == result_b.ship_recommendation
    assert result_a.blocking_groups == result_b.blocking_groups


# ---------------------------------------------------------------------------
# 10. MDE calibration (test-only home of the pre-simplification simulation)
# ---------------------------------------------------------------------------


def test_min_achievable_sign_flip_p_matches_2_pow_negative_k():
    assert gate_power.min_achievable_sign_flip_p(0) == 1.0
    assert gate_power.min_achievable_sign_flip_p(1) == pytest.approx(0.5)
    assert gate_power.min_achievable_sign_flip_p(2) == pytest.approx(0.25)
    assert gate_power.min_achievable_sign_flip_p(14) == pytest.approx(2.0**-14)


def _simulated_power_at_delta(d, delta, alpha_corrected, n_replicates, rng):
    """Brute-force power estimate for the rule the gate's verdict actually
    uses: shift a resampled, re-centered draw of `d` by -delta and measure
    how often the percentile bootstrap CI, two-sided at level
    1 - alpha_corrected, excludes 0 from above (hi < 0). This is the
    test-only calibration of power.py's closed form, not a number the gate
    reports. (It used to simulate the sign-flip permutation test, which is
    a diagnostic and not the verdict rule: audit finding, 2026-12-01.)"""
    n = d.shape[0]
    centered = d - d.mean()
    rejections = 0
    for _ in range(n_replicates):
        idx = rng.integers(0, n, size=n)
        replicate = centered[idx] - delta
        ci = gate_stats.percentile_mean_ci(replicate, 1.0 - alpha_corrected, 1000, rng)
        if ci.hi < 0.0:
            rejections += 1
    return rejections / n_replicates


def test_mde_uses_the_ci_rules_two_sided_tail_and_a_t_quantile():
    """The verdict CI is two-sided at level 1 - alpha_c, so excluding 0
    needs the (1 - alpha_c/2) quantile, and at small n the Student-t
    quantile with n-1 degrees of freedom, not the normal one (the old
    formula used z at 1 - alpha_c: 2.638 vs 2.865 at alpha_c = 0.05/12,
    and t = 3.07 at n = 15)."""
    n, sigma, alpha_c, power = 15, 1.3, 0.05 / 12, 0.80
    expected = sigma / math.sqrt(n) * (sp_stats.t.ppf(1.0 - alpha_c / 2.0, n - 1) + sp_stats.norm.ppf(power))
    assert gate_power.mde_normal_approx(n, sigma, alpha_c, power) == pytest.approx(expected)
    # Hard-coded reference values (so the test is not just the formula typed
    # twice): t_(0.99792, 14) = 3.417 plus z_0.8 = 0.842 over sqrt(15)/1.3.
    assert gate_power.mde_normal_approx(15, 1.3, 0.05 / 12, 0.80) == pytest.approx(1.4296, abs=1e-3)
    assert gate_power.n_star_normal_approx(1.3, 0.25, 0.05 / 12, 0.80) == 376.0


def test_n_star_degenerate_spreads():
    assert gate_power.n_star_normal_approx(0.0, 0.25, 0.05 / 12, 0.80) == 1.0
    assert math.isinf(gate_power.n_star_normal_approx(float("nan"), 0.25, 0.05 / 12, 0.80))


def test_gate_config_requires_n_pass_min(tmp_path):
    """n_pass_min is a deliberate safety setting, so a config that omits it
    must fail loudly, naming the key, instead of silently defaulting."""
    raw = GATE_YAML.read_text(encoding="ascii")
    stripped = "\n".join(line for line in raw.splitlines() if not line.startswith("n_pass_min"))
    path = tmp_path / "gate_no_floor.yaml"
    path.write_text(stripped, encoding="ascii")
    with pytest.raises(ValueError, match="n_pass_min"):
        gate_config.load_gate_config(path)


@pytest.mark.parametrize("sigma", [0.4, 1.3, 2.7])
@pytest.mark.parametrize("delta", [0.25, 0.5])
def test_n_star_is_the_smallest_n_whose_mde_reaches_delta(sigma, delta):
    """n* and the MDE must be one formula read in two directions."""
    alpha_c, power = 0.05 / 12, 0.80
    n_star = int(gate_power.n_star_normal_approx(sigma, delta, alpha_c, power))
    assert gate_power.mde_normal_approx(n_star, sigma, alpha_c, power) <= delta + 1e-12
    assert gate_power.mde_normal_approx(n_star - 1, sigma, alpha_c, power) > delta


@pytest.mark.parametrize(
    "sigma,delta,power",
    [
        (1e200, 0.25, 0.80),  # spread so large the answer overflows a float
        (1.3, 1e-20, 0.80),  # margin so small the answer overflows
        (1.3, 0.25, 1.0),  # power 1.0 needs infinite sample size (z = inf)
        (1.3, 0.25, 0.0),  # power 0.0 (z = -inf) must not crash either
        (1e14, 0.25, 0.80),  # n ~ 1e30: beyond what the t quantile accepts
    ],
)
def test_n_star_returns_inf_instead_of_crashing_on_extreme_inputs(sigma, delta, power):
    """compute_power_report calls n_star for every underpowered group, so one
    pathological group must not take down a whole gate run (the pre-change
    code returned inf here; a first rewrite raised OverflowError/TypeError)."""
    assert math.isinf(gate_power.n_star_normal_approx(sigma, delta, 0.05 / 12, power))


def test_infeasible_sign_flip_does_not_mean_the_verdict_can_never_fail():
    """'Structurally underpowered' is a statement about the sign-flip
    diagnostic (its smallest achievable p, 2**-k, exceeds alpha/m). It is
    NOT a statement that the verdict cannot FAIL: the verdict comes from the
    CI, and a tight, clearly negative group fails at n=5 even though the
    sign-flip test could never reject there. (The writeup used to say an
    underpowered bucket 'can mathematically never produce a FAIL'.)"""
    d = np.array([-3.0, -3.0, -3.5, -2.5, -3.0])
    report = gate_power.compute_power_report(
        d, alpha_corrected=0.05 / 12, power_target=0.80, delta=0.25, underpowered_mde_factor=2.0
    )
    assert report.structurally_underpowered is True
    control_df, treatment_df = _paired_df_from_d(d)
    result = decisions.run_gate(control_df, treatment_df, _fast_config())
    verdict = result.table.set_index("group").loc["Others", "verdict"]
    assert verdict == decisions.FAIL


@pytest.mark.parametrize("n", [15, 116])
def test_mde_normal_approx_tracks_simulated_power_curve(n):
    """Calibration check for the closed-form MDE (PLAN.md Section 6.4,
    D16): confirms simulated power genuinely increases with effect size
    around the closed-form MDE, and that power at the MDE itself lands
    in a broad neighborhood of the 80% target, rather than trusting the
    normal approximation blindly."""
    rng = np.random.default_rng(2000 + n)
    d = _bounded_lumpy_sample(rng, n, edge_prob=0.3)
    alpha_corrected = 0.05 / 12
    sigma = float(np.std(d, ddof=1))
    mde = gate_power.mde_normal_approx(n, sigma, alpha_corrected, 0.80)

    power_low = _simulated_power_at_delta(d, 0.3 * mde, alpha_corrected, 200, rng)
    power_at = _simulated_power_at_delta(d, mde, alpha_corrected, 200, rng)
    power_high = _simulated_power_at_delta(d, 2.0 * mde, alpha_corrected, 200, rng)

    assert power_low < power_high, (
        f"n={n}: simulated power did not increase with effect size "
        f"({power_low:.2f} at 0.3x MDE vs {power_high:.2f} at 2.0x MDE)"
    )
    # The closed form is conservative against the percentile bootstrap CI at
    # small n (that CI is narrower than the t-based interval the formula
    # assumes: the same effect behind the false-PASS finding), so power at
    # the MDE sits at or above the 80% target. A band that only bounds it
    # from below catches a formula that has become anti-conservative.
    assert power_at >= 0.65, (
        f"n={n}: simulated power at the closed-form MDE is {power_at:.2f}, expected at or above roughly the 80% target"
    )


def test_mde_feasibility_bound_flags_tie_dominated_group():
    """A group where almost every paired difference is exactly 0 (a
    tie-dominated bucket, e.g. Construction on the real data) cannot
    reject the sign-flip test at ANY effect size once the exact
    feasibility bound is checked: MDE must come back infinite, not a
    large-but-finite number the old simulation could misreport (see
    power.py's module docstring for the concrete bug this replaced)."""
    d = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.4])  # only 1 of 6 nonzero
    report = gate_power.compute_power_report(
        d, alpha_corrected=0.05 / 12, power_target=0.80, delta=0.25, underpowered_mde_factor=2.0
    )
    assert report.n_nonzero == 1
    assert math.isinf(report.mde)
    assert report.structurally_underpowered is True


def test_power_report_structurally_underpowered_flag_fires_for_tiny_groups():
    """A group at exactly n_min with a harsh Bonferroni correction: the
    smallest achievable exact sign-flip p-value (2**-n_nonzero) exceeds
    alpha/12, so the corrected test can never reject at any effect size;
    mde must come back infinite and the group must be flagged
    structurally underpowered via the exact feasibility bound (PLAN.md
    Section 6.4), not just a large-MDE heuristic."""
    rng = np.random.default_rng(1000)
    d = _bounded_lumpy_sample(rng, 5) - 0.3
    report = gate_power.compute_power_report(
        d, alpha_corrected=0.05 / 12, power_target=0.80, delta=0.25, underpowered_mde_factor=2.0
    )
    assert math.isinf(report.mde)
    assert report.structurally_underpowered is True
    assert report.n_star >= 5
    assert report.n_nonzero == 5


# ---------------------------------------------------------------------------
# 11. Reliability decomposition
# ---------------------------------------------------------------------------


def test_failure_transition_summary_counts_and_binomial():
    sids = [f"s{i}" for i in range(10)]
    cl = ["Others"] * 10
    control_fail = [False, False, False, False, False, False, True, True, False, True]
    treatment_fail = [False, False, False, False, False, False, False, False, True, True]
    rfs_control = [7.0, 8.0, 6.5, 7.5, 8.5, 6.0, 4.0, 4.0, 7.0, 4.0]
    rfs_treatment = [7.2, 7.8, 6.6, 7.4, 8.6, 6.1, 8.0, 8.0, 4.0, 4.0]
    control_df = _scored_df(sids, "champ", cl, rfs_control, failure_flags=control_fail)
    treatment_df = _scored_df(sids, "cand", cl, rfs_treatment, failure_flags=treatment_fail)

    ft = decisions.failure_transition_summary(control_df, treatment_df)
    assert ft.both_parsed == 6
    assert ft.control_only_failed == 2
    assert ft.treatment_only_failed == 1
    assert ft.both_failed == 1
    assert ft.n_discordant == 3

    expected_p = sp_stats.binomtest(1, 3, 0.5, alternative="two-sided").pvalue
    assert ft.binom_p == pytest.approx(expected_p)

    both_parsed_d = [7.2 - 7.0, 7.8 - 8.0, 6.6 - 6.5, 7.4 - 7.5, 8.6 - 8.5, 6.1 - 6.0]
    assert ft.mean_d_both_parsed == pytest.approx(np.mean(both_parsed_d))


def test_failure_transition_summary_no_discordant_pairs_is_safe():
    sids = [f"s{i}" for i in range(5)]
    cl = ["Others"] * 5
    control_df = _scored_df(sids, "champ", cl, [7.0] * 5, failure_flags=[False] * 5)
    treatment_df = _scored_df(sids, "cand", cl, [7.5] * 5, failure_flags=[False] * 5)
    ft = decisions.failure_transition_summary(control_df, treatment_df)
    assert ft.n_discordant == 0
    assert ft.binom_p == 1.0


def test_failure_transition_summary_not_part_of_gate_table():
    cfg = _load_config()
    rng = np.random.default_rng(1100)
    counts = {c: 12 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    rfs_control = _rfs_like(rng, len(sids))
    fail_flags_treatment = list(rng.random(len(sids)) < 0.1)
    rfs_treatment = np.where(fail_flags_treatment, 4.0, np.clip(rfs_control + rng.normal(0, 0.1, len(sids)), 4.0, 10.0))
    control_df = _scored_df(sids, "champ", cl, rfs_control, failure_flags=[False] * len(sids))
    treatment_df = _scored_df(sids, "cand", cl, rfs_treatment, failure_flags=fail_flags_treatment)

    result = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=1)
    assert "n_discordant" not in result.table.columns
    assert "binom_p" not in result.table.columns

    ft_before = decisions.failure_transition_summary(control_df, treatment_df)
    _ = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=2)  # different seed
    ft_after = decisions.failure_transition_summary(control_df, treatment_df)
    assert dataclasses.astuple(ft_before) == dataclasses.astuple(ft_after)


# ---------------------------------------------------------------------------
# 12. Ship policy
# ---------------------------------------------------------------------------

_SAFETY_CRITICAL = ("Construction", "Pedestrians", "Cyclists", "Cut-ins")


def _table_with_verdicts(overrides: dict) -> pd.DataFrame:
    verdicts = {g: decisions.PASS for g in buckets.GROUPS}
    verdicts.update(overrides)
    return pd.DataFrame({"group": list(buckets.GROUPS), "verdict": [verdicts[g] for g in buckets.GROUPS]})


def test_ship_recommendation_all_pass_is_ship():
    table = _table_with_verdicts({})
    ship, blocking = decisions._ship_recommendation(table, _SAFETY_CRITICAL)
    assert ship == decisions.SHIP
    assert blocking == []


def test_ship_recommendation_safety_critical_no_test_is_hold():
    table = _table_with_verdicts({"Construction": decisions.NO_TEST})
    ship, blocking = decisions._ship_recommendation(table, _SAFETY_CRITICAL)
    assert ship == decisions.HOLD
    assert "Construction" in blocking


def test_ship_recommendation_any_fail_is_no_ship():
    table = _table_with_verdicts({"Others": decisions.FAIL})
    ship, blocking = decisions._ship_recommendation(table, _SAFETY_CRITICAL)
    assert ship == decisions.NO_SHIP
    assert blocking == ["Others"]


# ---------------------------------------------------------------------------
# Interface-level checks (compute_paired_diffs / run_gate contract)
# ---------------------------------------------------------------------------


def test_compute_paired_diffs_columns_and_values():
    control_df = _scored_df(["a", "b"], "champ", ["Others", "Cyclists"], [7.0, 8.0])
    treatment_df = _scored_df(["a", "b"], "cand", ["Others", "Cyclists"], [6.5, 8.5])
    diffs = decisions.compute_paired_diffs(control_df, treatment_df)
    assert list(diffs.columns) == list(decisions.PAIRED_DIFF_COLUMNS)
    row_a = diffs[diffs["scenario_id"] == "a"].iloc[0]
    assert row_a["rfs_control"] == 7.0
    assert row_a["rfs_treatment"] == 6.5
    assert row_a["d"] == pytest.approx(-0.5)


def test_compute_paired_diffs_rejects_cluster_disagreement():
    control_df = _scored_df(["a"], "champ", ["Others"], [7.0])
    treatment_df = _scored_df(["a"], "cand", ["Cyclists"], [7.0])
    with pytest.raises(ValueError, match="cluster"):
        decisions.compute_paired_diffs(control_df, treatment_df)


def test_run_gate_rng_seed_determinism_end_to_end():
    cfg = _fast_config()
    rng = np.random.default_rng(900)
    counts = {c: 10 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    rfs_control = _rfs_like(rng, len(sids))
    rfs_treatment = np.clip(rfs_control + rng.normal(-0.05, 0.2, len(sids)), 4.0, 10.0)
    control_df = _scored_df(sids, "champ", cl, rfs_control)
    treatment_df = _scored_df(sids, "cand", cl, rfs_treatment)

    result_a = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=123)
    result_b = decisions.run_gate(control_df, treatment_df, cfg, rng_seed=123)
    pd.testing.assert_frame_equal(result_a.table, result_b.table)


def test_run_gate_covariates_df_wiring_end_to_end():
    """The orchestrator will pass covariates_df built from index.parquet
    (scenario_id, ego_speed_mps, routing_command); confirm run_gate
    threads it through to the adjustment columns without crashing, and
    that groups too degenerate/thin to support adjustment come back
    with NaN + an explanatory note (never a crash, never silence)."""
    cfg = _load_config()
    rng = np.random.default_rng(950)
    counts = {c: 12 for c in taxonomy.CLUSTERS}
    sids, cl = _cluster_assignment(counts)
    rfs_control = _rfs_like(rng, len(sids))
    rfs_treatment = np.clip(rfs_control + rng.normal(0.0, 0.2, len(sids)), 4.0, 10.0)
    control_df = _scored_df(sids, "champ", cl, rfs_control)
    treatment_df = _scored_df(sids, "cand", cl, rfs_treatment)

    speed = rng.uniform(0.0, 20.0, len(sids))
    routing = rng.choice(["GO_STRAIGHT", "GO_LEFT", "GO_RIGHT"], len(sids))
    covariates_df = pd.DataFrame({"scenario_id": sids, "ego_speed_mps": speed, "routing_command": routing})

    result = decisions.run_gate(control_df, treatment_df, cfg, covariates_df=covariates_df, rng_seed=1)

    tested = result.table[result.table["verdict"] != decisions.NO_TEST]
    for _, row in tested.iterrows():
        if pd.isna(row["mean_diff_adjusted"]):
            assert row["adjustment_note"], f"{row['group']}: unavailable adjustment with no reason"
        else:
            # Regression-adjustment property: adjustment never moves the
            # point estimate (adjust.py's module docstring has the proof).
            assert row["mean_diff_adjusted"] == pytest.approx(row["mean_diff"])


def test_run_gate_covariates_df_missing_scenario_raises():
    cfg = _fast_config()
    control_df, treatment_df = _paired_df_from_d(np.array([0.1, -0.2, 0.0, 0.15, -0.05]))
    covariates_df = pd.DataFrame(
        {
            "scenario_id": ["s0", "s1", "s2"],  # missing s3, s4
            "ego_speed_mps": [1.0, 2.0, 3.0],
            "routing_command": ["GO_STRAIGHT"] * 3,
        }
    )
    with pytest.raises(ValueError, match="scenario_id"):
        decisions.run_gate(control_df, treatment_df, cfg, covariates_df=covariates_df, rng_seed=1)


def test_gate_config_loads_from_yaml_with_expected_values():
    cfg = gate_config.load_gate_config(GATE_YAML)
    assert cfg.alpha == 0.05
    assert cfg.delta_rfs == 0.25
    assert cfg.n_min == 5
    assert cfg.bootstrap_resamples == 10000
    assert cfg.permutation_exact_max_n == 14
    assert cfg.permutation_mc_draws == 20000
    assert cfg.power_target == 0.80
    assert cfg.underpowered_mde_factor == 2.0
    assert cfg.safety_critical_buckets == ("Construction", "Pedestrians", "Cyclists", "Cut-ins")


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_score_is_refused_rather_than_softening_the_verdict(bad):
    sids = [f"s{i}" for i in range(20)]
    clusters = ["Cyclists"] * 20
    control = _scored_df(sids, "champ", clusters, np.full(20, 9.0))
    treatment = _scored_df(sids, "cand", clusters, np.r_[bad, np.full(19, 5.0)])

    with pytest.raises(ValueError, match="non-finite rfs"):
        decisions.compute_paired_diffs(control, treatment)
