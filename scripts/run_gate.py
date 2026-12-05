#!/usr/bin/env python
"""CLI entry point for PLAN.md Section 6.2/6.5's regression gate: compare
two scored model runs (control = champion, treatment = candidate),
scenario-paired, and render the per-group verdict table plus a ship
recommendation.

Usage examples:
    # PLAN.md Section 6.5: the A/A placebo, run before trusting the real
    # comparison (expected: all-PASS, degenerate zero-width intervals).
    python scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_bf16_rep \
        --out data/scores/gate_aa_placebo.csv

    # The real comparison this project exists to make.
    python scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_int4 \
        --out data/scores/gate_champion_vs_int4.csv

Reads `--scores-dir/<model_id>.parquet` (from scripts/score_predictions.py)
and `--cache-dir/index.parquet` (for the speed/routing covariates used by
the Section 6.3 adjustment). Pure numpy/pandas/scipy: no GPU, no TF, no
waymo_open_dataset needed.

`--report-dir`, if given, also renders the full PLAN.md Section 7 report
(report.md/report.html/plots) into that directory via
e2egate.report.render, from the exact same scored frames and gate
result already computed above: no re-reading, no re-scoring.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from e2egate import provenance  # noqa: E402
from e2egate.data import cache as cache_mod  # noqa: E402
from e2egate.eval import scoring  # noqa: E402
from e2egate.gate import decisions  # noqa: E402
from e2egate.gate.config import load_gate_config  # noqa: E402
from e2egate.report.render import ReportContext, write_report  # noqa: E402

_SUMMARY_COLUMNS = (
    "group",
    "n",
    "mean_diff",
    "ci_lo",
    "ci_hi",
    "p_sign_flip",
    "verdict",
    "annotation",
    "mde",
    "n_star",
    "n_nonzero",
    "variance_explained_frac",
)


def _record(output: Path, args: argparse.Namespace, control: Path, treatment: Path) -> None:
    inputs = {"control_scores": control, "treatment_scores": treatment, "gate_config": args.config}
    settings = {
        "control": args.control,
        "treatment": args.treatment,
        "rng_seed": args.rng_seed,
        "covariates": not args.no_covariates,
        "allow_mismatch": args.allow_mismatch,
    }
    if not args.no_covariates:
        inputs["cache_index"] = cache_mod.index_path(args.cache_dir)
    provenance.write_record(output, step="gate", inputs=inputs, settings=settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="champion model_id")
    parser.add_argument("--treatment", required=True, help="candidate model_id")
    parser.add_argument("--scores-dir", type=Path, default=Path("data/scores"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--config", type=Path, default=Path("configs/gate.yaml"))
    parser.add_argument("--out", type=Path, default=None, help="write the full table (csv)")
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument(
        "--no-covariates",
        action="store_true",
        help="skip the Section 6.3 covariate-adjusted estimate",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="also render the PLAN.md Section 7 report (report.md/report.html/plots) here",
    )
    parser.add_argument(
        "--placebo",
        action="store_true",
        help="mark this run as an A/A placebo for the report's A/A section (PLAN.md Section 6.5); "
        "never affects the gate computation itself, only report.render's presentation",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="compare runs even if their records show different model revisions, libraries or cache",
    )
    args = parser.parse_args()

    config = load_gate_config(args.config)
    control_path = scoring.scored_path(args.scores_dir, args.control)
    treatment_path = scoring.scored_path(args.scores_dir, args.treatment)
    control_df = scoring.read_scored(control_path)
    treatment_df = scoring.read_scored(treatment_path)
    try:
        for warning in provenance.check_comparable(control_path, treatment_path):
            print(f"warning: {warning}")
    except provenance.ProvenanceMismatch as mismatch:
        if not args.allow_mismatch:
            parser.error(f"{mismatch} (--allow-mismatch to compare anyway)")
        print(f"warning: {mismatch}")

    covariates_df = None
    if not args.no_covariates:
        index_df = cache_mod.read_index(args.cache_dir)
        covariates_df = index_df[["scenario_id", "ego_speed_mps", "routing_command"]]

    result = decisions.run_gate(
        control_df,
        treatment_df,
        config,
        covariates_df=covariates_df,
        rng_seed=args.rng_seed,
    )

    print(f"=== gate: {args.control} (control) vs {args.treatment} (treatment) ===")
    print(f"ship_recommendation: {result.ship_recommendation}")
    print(f"blocking_groups: {result.blocking_groups}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(result.table[list(_SUMMARY_COLUMNS)].to_string(index=False))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.table.to_csv(args.out, index=False)
        _record(args.out, args, control_path, treatment_path)
        print(f"\nfull table written to {args.out}")

    if args.report_dir is not None:
        ctx = ReportContext(
            gate_result=result,
            control_model_id=args.control,
            treatment_model_id=args.treatment,
            control_df=control_df,
            treatment_df=treatment_df,
            delta=config.delta_rfs,
            is_placebo=args.placebo,
        )
        write_report(ctx, args.report_dir)
        _record(args.report_dir / "report.md", args, control_path, treatment_path)
        print(f"report written to {args.report_dir}")


if __name__ == "__main__":
    main()
