#!/usr/bin/env python
"""CLI entry point for PLAN.md Section 6.1's scoring step: turn Phase
2's prediction parquets into scored-results parquets using the real RFS
oracle (e2egate.eval.rfs_official, D15).

Usage examples:
    python scripts/score_predictions.py --model kinematic
    python scripts/score_predictions.py --model all

Pure numpy/pandas: runs anywhere the base repo dependencies are
installed (no TF, no waymo_open_dataset, no torch; see D15 on why the
oracle only needs the vendored rater_feedback_utils.py file). Reads
`--predictions-dir/<model_id>.parquet` and the eval cache at
`--cache-dir`; writes `--out-dir/<model_id>.parquet`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from e2egate import provenance  # noqa: E402
from e2egate.data import cache as cache_mod  # noqa: E402
from e2egate.eval import scoring  # noqa: E402
from e2egate.models import schema  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(schema.MODEL_IDS) + ["all"])
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("data/predictions"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/scores"))
    args = parser.parse_args()

    model_ids = list(schema.MODEL_IDS) if args.model == "all" else [args.model]

    for model_id in model_ids:
        pred_path = schema.predictions_path(args.predictions_dir, model_id)
        t0 = time.time()
        rows = scoring.score_predictions(args.cache_dir, pred_path)
        out_path = scoring.scored_path(args.out_dir, model_id)
        scoring.write_scored(out_path, rows)
        inputs = {"predictions": pred_path, "cache_index": cache_mod.index_path(args.cache_dir)}
        provenance.write_record(out_path, step="score", inputs=inputs, settings={"model_id": model_id})
        elapsed = time.time() - t0

        df = scoring.read_scored(out_path)
        n_fail = int(df["failure_flag"].sum())
        print(
            f"=== {model_id}: scored {len(df)} scenarios in {elapsed:.1f}s -> {out_path} ==="
        )
        print(f"  mean_rfs: {df['rfs'].mean():.4f}")
        print(f"  n_failures: {n_fail} ({n_fail / len(df):.1%})")


if __name__ == "__main__":
    main()
