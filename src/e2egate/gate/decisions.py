"""The regression gate's decision pipeline (PLAN.md Section 6.2/6.5): the
public entry points `compute_paired_diffs`, `run_gate`, and
`failure_transition_summary` that the orchestrator calls directly for
real gate runs.

Composes e2egate.gate.stats (percentile bootstrap CI, sign-flip
permutation), e2egate.gate.power (closed-form MDE/n*), and
e2egate.gate.adjust (regression adjustment) into one table with exactly
the 12 fixed groups from e2egate.eval.buckets.GROUPS, in that order,
plus a deterministic ship recommendation.

One judgment call PLAN.md Section 6.2 leaves slightly open, documented
in place rather than silently resolved: ship-recommendation HOLD's
"blocking groups" are Overall (if not PASS) plus any safety-critical
bucket that is not PASS, which includes NO-TEST safety-critical
buckets, not only INCONCLUSIVE ones. PLAN.md's prose says "list the
blocking INCONCLUSIVE groups", but the SHIP rule itself requires every
safety-critical bucket to PASS; a safety-critical bucket that landed
NO-TEST (e.g. too few Construction scenarios this run) blocks SHIP
exactly as much as an INCONCLUSIVE one does, so it is reported as
blocking too rather than silently omitted from the list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from e2egate.eval import buckets, scoring
from e2egate.gate import adjust as gate_adjust
from e2egate.gate import power as gate_power
from e2egate.gate import stats as gate_stats
from e2egate.gate.config import GateConfig

NO_TEST = "NO-TEST"
PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"
ANNOTATION_SUBMARGIN = "statistically detectable regression, smaller than margin"
ANNOTATION_PASS_N_TOO_SMALL = (
    "CI clears the margin but n is below the minimum for a PASS claim"
)

# Floating-point slack when comparing a CI bound to the -delta margin; matches
# gate/stats.py's _TOL and gate/power.py's _MDE_TOL.
_MARGIN_TOL = 1e-9

SHIP = "SHIP"
NO_SHIP = "NO-SHIP"
HOLD = "HOLD"

PAIRED_DIFF_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "cluster",
    "rfs_control",
    "rfs_treatment",
    "d",
)

_REQUIRED_COVARIATE_COLUMNS = ("scenario_id", "ego_speed_mps", "routing_command")


def compute_paired_diffs(
    control_df: pd.DataFrame, treatment_df: pd.DataFrame
) -> pd.DataFrame:
    """Inner-join control and treatment scored-results on scenario_id.

    Both inputs must be single-model frames matching
    e2egate.eval.scoring.SCORED_COLUMNS. Returns columns
    `PAIRED_DIFF_COLUMNS`: scenario_id, cluster, rfs_control,
    rfs_treatment, d (= rfs_treatment - rfs_control).

    Raises ValueError, naming the offending scenario_ids, if the two
    frames do not share the exact same scenario_id set, if either frame
    has duplicate scenario_ids, or if the two frames disagree about a
    shared scenario's cluster. Silently dropping mismatched rows would
    quietly change which scenarios feed the gate, which is exactly the
    kind of error a ship gate must never hide.
    """
    for name, df in (("control_df", control_df), ("treatment_df", treatment_df)):
        missing = [c for c in scoring.SCORED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"{name} is missing required column(s) {missing}; expected columns "
                f"matching e2egate.eval.scoring.SCORED_COLUMNS: {scoring.SCORED_COLUMNS}"
            )
        dups = df.loc[df["scenario_id"].duplicated(), "scenario_id"].unique().tolist()
        if dups:
            raise ValueError(f"{name} has duplicate scenario_id value(s): {sorted(dups)[:10]}")
        # A NaN would blank a group's interval and read as INCONCLUSIVE, which can
        # turn a NO-SHIP into a HOLD without a word.
        non_finite = int((~np.isfinite(df["rfs"].to_numpy(dtype=float))).sum())
        if non_finite:
            raise ValueError(f"{name} has {non_finite} non-finite rfs value(s)")

    control_ids = set(control_df["scenario_id"])
    treatment_ids = set(treatment_df["scenario_id"])
    if control_ids != treatment_ids:
        only_control = sorted(control_ids - treatment_ids)
        only_treatment = sorted(treatment_ids - control_ids)
        raise ValueError(
            "control_df and treatment_df do not share the same scenario_id set: "
            f"{len(only_control)} scenario(s) only in control (e.g. {only_control[:5]}), "
            f"{len(only_treatment)} scenario(s) only in treatment (e.g. {only_treatment[:5]}). "
            "Both models must be scored on the identical scenario set for a paired gate; "
            "refusing to silently drop the mismatched rows."
        )

    merged = control_df[["scenario_id", "cluster", "rfs"]].merge(
        treatment_df[["scenario_id", "cluster", "rfs"]],
        on="scenario_id",
        suffixes=("_control", "_treatment"),
        how="inner",
    )
    bad_cluster = merged.loc[
        merged["cluster_control"] != merged["cluster_treatment"], "scenario_id"
    ].tolist()
    if bad_cluster:
        raise ValueError(
            "control_df and treatment_df disagree about the cluster for shared "
            f"scenario_id(s): {sorted(bad_cluster)[:10]}. Both models must be scored "
            "against the same scenario metadata."
        )

    merged["cluster"] = merged["cluster_control"]
    merged["d"] = merged["rfs_treatment"] - merged["rfs_control"]
    return merged[list(PAIRED_DIFF_COLUMNS)].reset_index(drop=True)


@dataclass(frozen=True)
class FailureTransition:
    both_parsed: int
    control_only_failed: int
    treatment_only_failed: int
    both_failed: int
    n_discordant: int
    binom_p: float
    mean_d_both_parsed: float
    overall_mean_d: float


def failure_transition_summary(
    control_df: pd.DataFrame, treatment_df: pd.DataFrame
) -> FailureTransition:
    """Reliability-vs-quality decomposition (PLAN.md Section 6.2),
    computed once at the Overall level, never per-bucket.

    A malformed prediction is scored at the RFS floor rather than
    dropped, so a candidate that merely fails to produce a parseable
    trajectory more often will show a lower mean RFS even if its
    trajectory quality, on the scenarios it does parse, is identical to
    the champion's. This function separates the two: it cross-tabulates
    each scenario's parse status under both models, restricts the mean
    paired difference to scenarios both models parsed, and runs an
    exact two-sided binomial test on the discordant pairs (scenarios
    where exactly one model failed) against a fair coin: if
    quantization had no effect on reliability, which model happens to
    fail on a given scenario is a coin flip.

    This is strictly descriptive: "both models parsed" is a
    post-treatment outcome (whether a model fails depends on which
    model it is), so restricting to it is a selection, not an
    identification strategy, and this function computes no verdict. It
    is deliberately not part of `run_gate`'s per-group table or the
    ship recommendation: e2egate.report.render calls it separately,
    once, for the report's own diagnostic section.
    """
    diffs = compute_paired_diffs(control_df, treatment_df)
    control_fail = control_df.set_index("scenario_id")["failure_flag"]
    treatment_fail = treatment_df.set_index("scenario_id")["failure_flag"]

    c_failed = diffs["scenario_id"].map(control_fail)
    t_failed = diffs["scenario_id"].map(treatment_fail)

    both_parsed_mask = (~c_failed) & (~t_failed)
    control_only_mask = c_failed & ~t_failed
    treatment_only_mask = (~c_failed) & t_failed
    both_failed_mask = c_failed & t_failed

    both_parsed = int(both_parsed_mask.sum())
    control_only_failed = int(control_only_mask.sum())
    treatment_only_failed = int(treatment_only_mask.sum())
    both_failed = int(both_failed_mask.sum())
    n_discordant = control_only_failed + treatment_only_failed

    if n_discordant > 0:
        binom_p = float(
            binomtest(treatment_only_failed, n_discordant, 0.5, alternative="two-sided").pvalue
        )
    else:
        binom_p = 1.0

    mean_d_both_parsed = (
        float(diffs.loc[both_parsed_mask, "d"].mean()) if both_parsed > 0 else float("nan")
    )
    overall_mean_d = float(diffs["d"].mean())

    return FailureTransition(
        both_parsed=both_parsed,
        control_only_failed=control_only_failed,
        treatment_only_failed=treatment_only_failed,
        both_failed=both_failed,
        n_discordant=n_discordant,
        binom_p=binom_p,
        mean_d_both_parsed=mean_d_both_parsed,
        overall_mean_d=overall_mean_d,
    )


def decide_zone(
    lo: float,
    hi: float,
    delta: float,
    n: Optional[int] = None,
    n_pass_min: int = 0,
) -> tuple[str, Optional[str]]:
    """The three-zone decision rule (PLAN.md Section 6.2), applied to an
    already-computed CI `[lo, hi]` for the mean paired difference.
    Bypassable in tests without touching bootstrap/permutation code at
    all (PLAN.md Section 6.7 test 5).

    A CI bound within `_MARGIN_TOL` of -delta counts as sitting on the
    margin (INCONCLUSIVE): the mean of n copies of -delta is not
    bit-identical to -delta (it is off by 1 ulp for some n, in either
    direction), so a bare `lo > -delta` flips between PASS and FAIL on
    rounding noise.

    A PASS also needs `n >= n_pass_min` (when `n` is given). PASS is the
    safety claim, and at small n the bootstrap CI's false-PASS rate at the
    margin is many times nominal (see configs/gate.yaml): a group that
    clears the margin but is too small to certify is INCONCLUSIVE, with an
    annotation saying why. FAIL is never gated by n."""
    if lo > -delta + _MARGIN_TOL:
        if n is not None and n < n_pass_min:
            return INCONCLUSIVE, ANNOTATION_PASS_N_TOO_SMALL
        annotation = ANNOTATION_SUBMARGIN if hi < 0 else None
        return PASS, annotation
    if hi < -delta - _MARGIN_TOL:
        return FAIL, None
    return INCONCLUSIVE, None


def _sensitivity_col(delta: float) -> str:
    return f"verdict_delta_{delta:.2f}".replace(".", "p")


@dataclass
class GateResult:
    table: pd.DataFrame
    ship_recommendation: str
    blocking_groups: list[str]


@dataclass
class _GroupComputation:
    group: str
    n: int
    mean_diff: float
    ci_lo: float
    ci_hi: float
    p_sign_flip: float
    verdict: str
    annotation: Optional[str]
    mde: float
    n_star: float
    n_nonzero: int
    structurally_underpowered: bool
    mean_diff_adjusted: float
    variance_explained_frac: float
    adjustment_note: str
    sensitivity: dict[float, str]


def _no_test_computation(
    group: str, d: np.ndarray, delta_sensitivity: Sequence[float]
) -> _GroupComputation:
    n = d.shape[0]
    mean_diff = float(np.mean(d)) if n > 0 else float("nan")
    return _GroupComputation(
        group=group,
        n=n,
        mean_diff=mean_diff,
        ci_lo=float("nan"),
        ci_hi=float("nan"),
        p_sign_flip=float("nan"),
        verdict=NO_TEST,
        annotation=None,
        mde=float("nan"),
        n_star=float("nan"),
        n_nonzero=0,
        structurally_underpowered=False,
        mean_diff_adjusted=float("nan"),
        variance_explained_frac=float("nan"),
        adjustment_note="NO-TEST group (n < n_min)",
        sensitivity={delta: NO_TEST for delta in delta_sensitivity},
    )


def _compute_group(
    group: str,
    d: np.ndarray,
    covariates: Optional[pd.DataFrame],
    config: GateConfig,
    m: int,
    seed_seq: np.random.SeedSequence,
) -> _GroupComputation:
    n = d.shape[0]
    if n < config.n_min:
        return _no_test_computation(group, d, config.delta_sensitivity)

    rng_bonf, rng_perm = (np.random.default_rng(s) for s in seed_seq.spawn(2))

    mean_diff = float(np.mean(d))

    bonf_level = 1.0 - config.alpha / m
    ci = gate_stats.percentile_mean_ci(d, bonf_level, config.bootstrap_resamples, rng_bonf)

    perm = gate_stats.sign_flip_permutation_test(
        d,
        exact_max_n=config.permutation_exact_max_n,
        mc_draws=config.permutation_mc_draws,
        rng=rng_perm,
    )

    verdict, annotation = decide_zone(
        ci.lo, ci.hi, config.delta_rfs, n=n, n_pass_min=config.n_pass_min
    )
    sensitivity = {
        delta: decide_zone(ci.lo, ci.hi, delta, n=n, n_pass_min=config.n_pass_min)[0]
        for delta in config.delta_sensitivity
    }

    alpha_corrected = config.alpha / m
    power_result = gate_power.compute_power_report(
        d,
        alpha_corrected=alpha_corrected,
        power_target=config.power_target,
        delta=config.delta_rfs,
        underpowered_mde_factor=config.underpowered_mde_factor,
    )

    if covariates is not None:
        adj = gate_adjust.covariate_adjusted_estimate(d, covariates)
        mean_diff_adjusted = adj.mean_diff_adjusted
        variance_explained_frac = adj.variance_explained_frac
        adjustment_note = adj.reason
    else:
        mean_diff_adjusted = float("nan")
        variance_explained_frac = float("nan")
        adjustment_note = "no covariates_df supplied"

    return _GroupComputation(
        group=group,
        n=n,
        mean_diff=mean_diff,
        ci_lo=ci.lo,
        ci_hi=ci.hi,
        p_sign_flip=perm.p_value,
        verdict=verdict,
        annotation=annotation,
        mde=power_result.mde,
        n_star=power_result.n_star,
        n_nonzero=power_result.n_nonzero,
        structurally_underpowered=power_result.structurally_underpowered,
        mean_diff_adjusted=mean_diff_adjusted,
        variance_explained_frac=variance_explained_frac,
        adjustment_note=adjustment_note,
        sensitivity=sensitivity,
    )


def _ship_recommendation(
    table: pd.DataFrame, safety_critical_buckets: Sequence[str]
) -> tuple[str, list[str]]:
    verdict_by_group = dict(zip(table["group"], table["verdict"]))
    fail_groups = [g for g, v in verdict_by_group.items() if v == FAIL]
    if fail_groups:
        return NO_SHIP, sorted(fail_groups)

    non_passing_safety = [
        b for b in safety_critical_buckets if verdict_by_group.get(b) != PASS
    ]
    overall_verdict = verdict_by_group[buckets.OVERALL]
    if overall_verdict == PASS and not non_passing_safety:
        return SHIP, []

    blocking = []
    if overall_verdict != PASS:
        blocking.append(buckets.OVERALL)
    blocking.extend(b for b in non_passing_safety if b not in blocking)
    return HOLD, blocking


def run_gate(
    control_df: pd.DataFrame,
    treatment_df: pd.DataFrame,
    config: GateConfig,
    covariates_df: Optional[pd.DataFrame] = None,
    rng_seed: int = 0,
) -> GateResult:
    """Run the full Section 6.2-6.5 pipeline. Every one of the 12 fixed
    e2egate.eval.buckets.GROUPS appears as exactly one row of
    `table`, always, in GROUPS order.

    `rng_seed` threads through every stochastic step (bootstrap
    resampling, permutation Monte Carlo) via one numpy SeedSequence
    spawned once per group and once more per stochastic sub-step within
    a group, so the same inputs plus the same seed always produce the
    exact same `table` regardless of execution order.
    """
    diffs = compute_paired_diffs(control_df, treatment_df)

    covariates_by_id = None
    if covariates_df is not None:
        missing_cov_cols = [
            c for c in _REQUIRED_COVARIATE_COLUMNS if c not in covariates_df.columns
        ]
        if missing_cov_cols:
            raise ValueError(f"covariates_df is missing required column(s): {missing_cov_cols}")
        cov_dups = (
            covariates_df.loc[covariates_df["scenario_id"].duplicated(), "scenario_id"]
            .unique()
            .tolist()
        )
        if cov_dups:
            raise ValueError(f"covariates_df has duplicate scenario_id value(s): {sorted(cov_dups)[:10]}")
        missing_ids = set(diffs["scenario_id"]) - set(covariates_df["scenario_id"])
        if missing_ids:
            raise ValueError(
                f"covariates_df is missing {len(missing_ids)} scenario_id(s) present in "
                f"the paired-diff data, e.g. {sorted(missing_ids)[:5]}"
            )
        covariates_by_id = covariates_df.set_index("scenario_id")

    scenario_clusters = dict(zip(diffs["scenario_id"], diffs["cluster"]))
    group_ids = buckets.group_scenario_ids(scenario_clusters)

    m = len(buckets.GROUPS)
    group_seed_seqs = np.random.SeedSequence(rng_seed).spawn(m)

    computations: list[_GroupComputation] = []
    for i, group in enumerate(buckets.GROUPS):
        ids = set(group_ids[group])
        sub = diffs[diffs["scenario_id"].isin(ids)]
        d = sub["d"].to_numpy(dtype=float)

        cov_sub = None
        if covariates_by_id is not None:
            cov_sub = covariates_by_id.reindex(sub["scenario_id"])

        computations.append(
            _compute_group(group, d, cov_sub, config, m, group_seed_seqs[i])
        )

    all_deltas = list(config.delta_sensitivity)
    rows = []
    for c in computations:
        row = {
            "group": c.group,
            "n": c.n,
            "mean_diff": c.mean_diff,
            "ci_lo": c.ci_lo,
            "ci_hi": c.ci_hi,
            "p_sign_flip": c.p_sign_flip,
            "verdict": c.verdict,
            "annotation": c.annotation,
            "mde": c.mde,
            "n_star": c.n_star,
            "n_nonzero": c.n_nonzero,
            "structurally_underpowered": c.structurally_underpowered,
            "mean_diff_adjusted": c.mean_diff_adjusted,
            "variance_explained_frac": c.variance_explained_frac,
            "adjustment_note": c.adjustment_note,
        }
        for delta in all_deltas:
            row[_sensitivity_col(delta)] = c.sensitivity[delta]
        rows.append(row)

    table = pd.DataFrame(rows)
    ship, blocking = _ship_recommendation(table, config.safety_critical_buckets)
    return GateResult(table=table, ship_recommendation=ship, blocking_groups=blocking)
