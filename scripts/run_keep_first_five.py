#!/usr/bin/env python
"""Run the comparison fixed in docs/keep_first_five_rule.md.

Usage:
    python scripts/run_keep_first_five.py --work-dir /tmp/keep5

Reads saved champion and candidate predictions and the eval cache, writes repaired
copies and all scores under `--work-dir` (never over the originals), and writes the
aggregate report to `--out`. No GPU and no new model runs. Stops before writing the
report if the strict figures do not match the published ones.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from e2egate import provenance
from e2egate.data import cache
from e2egate.eval import buckets, scoring
from e2egate.gate.config import load_gate_config
from e2egate.models import schema
from e2egate.results import keep_first_five

ROLES = {"champion": "qwen_zs_bf16", "candidate": "qwen_zs_int4"}
PUBLISHED_OVERALL = (-0.307, -0.564, -0.052)  # difference, interval low, interval high


def _score(cache_dir: Path, predictions: Path) -> pd.DataFrame:
    return scoring.rows_to_dataframe(scoring.score_predictions(cache_dir, predictions))


def _check_published(run: keep_first_five.Comparison) -> None:
    row = run.gate(run.strict).table.set_index("group").loc[buckets.OVERALL]
    got = tuple(round(float(row[c]), 3) for c in ("mean_diff", "ci_lo", "ci_hi"))
    if got != PUBLISHED_OVERALL:
        raise SystemExit(f"strict Overall {got} does not match the published {PUBLISHED_OVERALL}; nothing written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("data/predictions"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/gate.yaml"))
    parser.add_argument("--out", type=Path, default=Path("docs/keep_first_five_results.md"))
    args = parser.parse_args()
    if args.work_dir.resolve() == args.predictions_dir.resolve():
        parser.error("--work-dir must differ from --predictions-dir: saved predictions are never overwritten")

    strict, ruled, recovered = {}, {}, {}
    inputs = {"cache_index": cache.index_path(args.cache_dir), "gate_config": args.config}
    for role, model_id in ROLES.items():
        source = schema.predictions_path(args.predictions_dir, model_id)
        inputs[f"{role}_predictions"] = source
        repaired, recovered[role] = keep_first_five.keep_first_five(schema.read_predictions(source))
        target = schema.predictions_path(args.work_dir, model_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        repaired.to_parquet(target, index=False)
        strict[role] = _score(args.cache_dir, source)
        ruled[role] = _score(args.cache_dir, target)

    run = keep_first_five.Comparison(
        strict=strict,
        ruled=ruled,
        recovered=recovered,
        index=cache.read_index(args.cache_dir),
        config=load_gate_config(args.config),
    )
    _check_published(run)
    args.out.write_text(keep_first_five.render_report(run), encoding="ascii", newline="\n")
    provenance.write_record(args.out, step="keep_first_five", inputs=inputs, settings={})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
