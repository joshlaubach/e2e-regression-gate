#!/usr/bin/env python
"""Synthetic-fixture demo (PLAN.md D7, Section 7): builds a small
synthetic eval cache, two synthetic "models" (a near-perfect champion
and a deliberately regressed candidate) plus an A/A placebo arm, scores
everything through the REAL RFS oracle (e2egate.eval.scoring), runs the
REAL statistical gate (e2egate.gate.decisions.run_gate) on both, and
renders both as reports under examples/demo_report/. Zero real Waymo
data or registration is used; a fixed seed makes the whole run
reproducible byte-for-byte in its inputs (the rendered plots may still
differ at the byte level across matplotlib versions; see
report.render.write_report's docstring).

Usage:
    python scripts/run_demo.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from e2egate.data import cache as cache_mod  # noqa: E402
from e2egate.data import synthetic  # noqa: E402
from e2egate.data import taxonomy  # noqa: E402
from e2egate.eval import scoring  # noqa: E402
from e2egate.gate import decisions  # noqa: E402
from e2egate.gate.config import load_gate_config  # noqa: E402
from e2egate.models import schema  # noqa: E402
from e2egate.report.render import ReportContext, write_report  # noqa: E402

SEED = 20260706

# Scratch cache/predictions live under data/ (gitignored wholesale, see
# .gitignore's leading-slash /data/ rule), in their own subfolder so this
# script never touches the real data/cache, data/predictions, data/scores
# this repo also has on disk from the real Phase 1-3 runs.
SCRATCH_ROOT = REPO_ROOT / "data" / "demo_tmp"
CACHE_ROOT = SCRATCH_ROOT / "cache"
PREDICTIONS_ROOT = SCRATCH_ROOT / "predictions"

OUT_ROOT = REPO_ROOT / "examples" / "demo_report"

CHAMPION_ID = "demo_champion"
CANDIDATE_ID = "demo_candidate"
PLACEBO_ID = "demo_champion_rep"

# Construction gets fewer scenarios than n_min (5, configs/gate.yaml) on
# purpose: the demo report must render a real NO-TEST row, not just
# describe one in the abstract. Foreign Object Debris and Cyclists get
# more than the default so their injected regressions (below) clear the
# Bonferroni-corrected confidence level with n this small: verified
# empirically (see scripts/run_demo.py's own module docstring history /
# PLAN.md Section 7 charter: "verify this actually happens by running
# it", not by assuming a first guess at n and noise works). Every other
# cluster gets enough to clear n_min comfortably (not enough to PASS: the
# gate refuses a PASS below n_pass_min = 60, so in this demo only Overall,
# at 107 in total, can be certified). Total is 107, inside
# the charter's 60-120 range.
_DEFAULT_COUNT = 8
CLUSTER_COUNTS: dict[str, int] = {c: _DEFAULT_COUNT for c in taxonomy.CLUSTERS}
CLUSTER_COUNTS["Construction"] = 3
CLUSTER_COUNTS["Foreign Object Debris"] = 25
CLUSTER_COUNTS["Cyclists"] = 15

_BASE_NOISE_STD = 0.15  # meters: a "close-but-not-exact" good prediction

# Two clusters get a deliberately regressed candidate (PLAN.md R8: the
# demo must always exercise the FAIL path, not just PASS). Foreign
# Object Debris gets pushed hard outside the RFS trust region (a clean,
# low-variance FAIL, at n=25); Cyclists (also safety-critical) gets a
# smaller, noisier shift sized to land the CI straddling -delta
# (INCONCLUSIVE) at n=15: both offset/noise/count combinations tuned
# empirically against the real oracle by running this script and
# inspecting gate_result.table["verdict"], not asserted from theory:
# RFS is flat inside each rater's trust region (no reward for exact
# precision there), so a small, honest regression is much more likely
# to land INCONCLUSIVE than FAIL at a Bonferroni-corrected confidence
# level and small n, which is itself a real, useful thing for a
# reviewer of this demo to notice, not just a construction detail.
_FAIL_CLUSTER = "Foreign Object Debris"
_FAIL_OFFSET = (3.0, 3.0)
_FAIL_NOISE_STD = 0.6
_INCONCLUSIVE_CLUSTER = "Cyclists"
_INCONCLUSIVE_OFFSET = (0.55, 0.0)
_INCONCLUSIVE_NOISE_STD = 0.5

# A couple of deliberate parse failures in the regressed cluster, so the
# failure-mode table in the rendered report has a genuine nonzero rate
# to show (mirrors the real qwen_zs_int4 run's higher failure rate).
_N_DELIBERATE_FAILURES = 2


def _jitter_waypoints(waypoints, rng: np.random.Generator, sigma: float, offset: tuple[float, float]):
    ox, oy = offset
    return tuple(
        cache_mod.Waypoint(
            t_offset_s=w.t_offset_s,
            x=w.x + ox + rng.normal(0.0, sigma),
            y=w.y + oy + rng.normal(0.0, sigma),
            z=w.z,
        )
        for w in waypoints
    )


def _build_predictions(
    cache_root: Path,
    model_id: str,
    rng: np.random.Generator,
    *,
    seed: int = 0,
    regressed: dict[str, tuple[tuple[float, float], float]] | None = None,
    failure_scenario_ids: frozenset[str] = frozenset(),
) -> list[schema.PredictionRow]:
    """One synthetic model's predictions over the whole cache: a small
    Gaussian jitter of the scenario's own ground-truth trajectory
    (never the rater trajectories themselves, which would be
    circular), with an optional per-cluster offset/noise override for
    scenarios whose cluster is a key of `regressed`."""
    config_hash = schema.model_config_hash({"model_id": model_id, "kind": "synthetic-demo", "seed": seed})
    rows = []
    for scenario_id in cache_mod.list_scenario_ids(cache_root):
        if scenario_id in failure_scenario_ids:
            rows.append(
                schema.failure_row(
                    scenario_id=scenario_id,
                    model_id=model_id,
                    model_config_hash_=config_hash,
                    seed=seed,
                    inference_ms=1.0,
                    raw_text="<demo: unparseable output>",
                )
            )
            continue
        record = cache_mod.read_scenario(cache_root, scenario_id)
        sigma, offset = _BASE_NOISE_STD, (0.0, 0.0)
        if regressed is not None and record.cluster in regressed:
            offset, sigma = regressed[record.cluster]
        waypoints = _jitter_waypoints(record.gt_trajectory.waypoints, rng, sigma, offset)
        rows.append(
            schema.PredictionRow(
                scenario_id=scenario_id,
                model_id=model_id,
                model_config_hash=config_hash,
                seed=seed,
                waypoints=waypoints,
                inference_ms=5.0,
                failure_flag=False,
                raw_text="",
            )
        )
    return rows


def _score(cache_root: Path, predictions_root: Path, rows: list[schema.PredictionRow], model_id: str):
    path = schema.predictions_path(predictions_root, model_id)
    schema.write_predictions(path, rows)
    df = schema.read_predictions(path)
    scenario_ids = cache_mod.list_scenario_ids(cache_root)
    schema.validate_predictions_or_raise(df, expected_scenario_ids=scenario_ids)
    scored_rows = scoring.score_predictions(cache_root, path)
    return scoring.rows_to_dataframe(scored_rows)


def main() -> None:
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT)

    rng = np.random.default_rng(SEED)
    index_df = synthetic.generate_synthetic_cache(CACHE_ROOT, seed=SEED, counts=CLUSTER_COUNTS)
    covariates_df = index_df[["scenario_id", "ego_speed_mps", "routing_command"]]

    champion_rows = _build_predictions(CACHE_ROOT, CHAMPION_ID, rng, seed=0)

    fail_cluster_ids = sorted(
        sid
        for sid in cache_mod.list_scenario_ids(CACHE_ROOT)
        if cache_mod.read_scenario(CACHE_ROOT, sid).cluster == _FAIL_CLUSTER
    )
    failure_scenario_ids = frozenset(fail_cluster_ids[:_N_DELIBERATE_FAILURES])

    candidate_rows = _build_predictions(
        CACHE_ROOT,
        CANDIDATE_ID,
        rng,
        seed=0,
        regressed={
            _FAIL_CLUSTER: (_FAIL_OFFSET, _FAIL_NOISE_STD),
            _INCONCLUSIVE_CLUSTER: (_INCONCLUSIVE_OFFSET, _INCONCLUSIVE_NOISE_STD),
        },
        failure_scenario_ids=failure_scenario_ids,
    )

    # The A/A placebo arm: bit-identical trajectories to the champion,
    # just a different seed field (functionally irrelevant: RFS
    # scoring never reads `seed`). This is exactly D14's "pipeline
    # determinism" branch of the real project's own A/A arm.
    placebo_rows = [
        schema.PredictionRow(
            scenario_id=r.scenario_id,
            model_id=PLACEBO_ID,
            model_config_hash=schema.model_config_hash({"model_id": PLACEBO_ID, "kind": "synthetic-demo", "seed": 1}),
            seed=1,
            waypoints=r.waypoints,
            inference_ms=r.inference_ms,
            failure_flag=r.failure_flag,
            raw_text=r.raw_text,
        )
        for r in champion_rows
    ]

    control_df = _score(CACHE_ROOT, PREDICTIONS_ROOT, champion_rows, CHAMPION_ID)
    treatment_df = _score(CACHE_ROOT, PREDICTIONS_ROOT, candidate_rows, CANDIDATE_ID)
    placebo_df = _score(CACHE_ROOT, PREDICTIONS_ROOT, placebo_rows, PLACEBO_ID)

    config = load_gate_config(REPO_ROOT / "configs" / "gate.yaml")

    # Both gate runs get the same speed/routing covariates (PLAN.md
    # Section 6.3) as the real make gate/report path does, so the demo's
    # "unadjusted vs. covariate-adjusted comparison" section actually
    # demonstrates real adjusted numbers rather than always reading "no
    # covariates_df supplied".
    aa_result = decisions.run_gate(
        control_df, placebo_df, config, covariates_df=covariates_df, rng_seed=SEED
    )
    real_result = decisions.run_gate(
        control_df, treatment_df, config, covariates_df=covariates_df, rng_seed=SEED
    )

    aa_ctx = ReportContext(
        gate_result=aa_result,
        control_model_id=CHAMPION_ID,
        treatment_model_id=PLACEBO_ID,
        control_df=control_df,
        treatment_df=placebo_df,
        delta=config.delta_rfs,
        is_placebo=True,
        is_synthetic=True,
    )
    real_ctx = ReportContext(
        gate_result=real_result,
        control_model_id=CHAMPION_ID,
        treatment_model_id=CANDIDATE_ID,
        control_df=control_df,
        treatment_df=treatment_df,
        delta=config.delta_rfs,
        is_placebo=False,
        is_synthetic=True,
    )

    write_report(aa_ctx, OUT_ROOT / "aa_placebo")
    write_report(real_ctx, OUT_ROOT / "champion_vs_candidate")

    print("=== demo: A/A placebo (champion vs champion-rep) ===")
    print(f"ship_recommendation: {aa_result.ship_recommendation}")
    print(aa_result.table["verdict"].value_counts().to_string())
    print()
    print("=== demo: champion vs candidate (the real comparison) ===")
    print(f"ship_recommendation: {real_result.ship_recommendation}")
    print(f"blocking_groups: {real_result.blocking_groups}")
    print(real_result.table["verdict"].value_counts().to_string())
    print()
    print(f"reports written to {OUT_ROOT}")


if __name__ == "__main__":
    main()
