#!/usr/bin/env python
"""CLI entry point for PLAN.md Section 5's four prediction runs.

Usage examples:
    python scripts/run_predictions.py --model kinematic
    python scripts/run_predictions.py --model qwen_zs_bf16
    python scripts/run_predictions.py --model qwen_zs_bf16_rep
    python scripts/run_predictions.py --model qwen_zs_int4
    python scripts/run_predictions.py --model all
    python scripts/run_predictions.py --model qwen_zs_bf16 --limit 8   # smoke test

`kinematic` runs anywhere (pure Python/numpy, CPU-only, no extra
install). The three `qwen_zs_*` models need the "model" extra (torch +
transformers + bitsandbytes on a CUDA GPU; see pyproject.toml);
verified on this project's hardware inside a WSL2 env-model venv, not
plain Windows Python (see PLAN.md's Decision log for why).

Writes one parquet per model to --out-dir (default data/predictions/,
gitignored) and prints a small operational summary (failure rate,
inference-time stats): no RFS/gate logic; that is Phase 3's job.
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
from e2egate.models import kinematic, runner, schema  # noqa: E402

_QWEN_CONFIG_FACTORIES = {
    "qwen_zs_bf16": "champion_config",
    "qwen_zs_bf16_rep": "aa_replicate_config",
    "qwen_zs_int4": "candidate_int4_config",
}


def _resolve_scenario_ids(cache_dir: Path, limit: int | None) -> list[str]:
    scenario_ids = cache_mod.list_scenario_ids(cache_dir)
    if limit is not None:
        scenario_ids = scenario_ids[:limit]
    return scenario_ids


def _record(path: Path, cache_dir: Path, settings: dict) -> None:
    inputs = {"cache_index": cache_mod.index_path(cache_dir)}
    provenance.write_record(path, step="predict", inputs=inputs, settings=settings)


def _run_kinematic(cache_dir: Path, out_dir: Path, limit: int | None) -> Path:
    scenario_ids = _resolve_scenario_ids(cache_dir, limit)
    predictor = kinematic.KinematicPredictor()
    path = runner.run_predictor_on_cache(
        predictor, cache_dir, out_dir, scenario_ids=scenario_ids
    )
    _record(path, cache_dir, {"model_id": predictor.model_id, "limit": limit})
    return path


def _run_qwen(
    model_id: str, cache_dir: Path, out_dir: Path, limit: int | None, seed: int | None
) -> Path:
    # Deferred: only import the heavy stack when a qwen_zs_* model is
    # actually requested (keeps `--model kinematic` usable without
    # env-model installed at all).
    from e2egate.models import qwen_zeroshot as qz

    factory = getattr(qz, _QWEN_CONFIG_FACTORIES[model_id])
    config = factory(seed) if seed is not None else factory()
    scenario_ids = _resolve_scenario_ids(cache_dir, limit)

    def _progress(i: int, n: int, row: schema.PredictionRow) -> None:
        status = "FAIL" if row.failure_flag else "ok"
        print(
            f"  [{model_id}] {i}/{n} {row.scenario_id} {status} "
            f"({row.inference_ms:.0f} ms)",
            flush=True,
        )

    predictor = qz.QwenZeroShotRunner(config)
    path = runner.run_predictor_on_cache(
        predictor, cache_dir, out_dir, scenario_ids=scenario_ids, progress=_progress
    )
    settings = {
        **config.config_dict(),
        "model_config_hash": predictor.model_config_hash,
        "hf_revision": config.hf_revision,
        "limit": limit,
    }
    _record(path, cache_dir, settings)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=list(schema.MODEL_IDS) + ["all"],
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/predictions"))
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only run the first N scenarios (smoke testing); default: all",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="override a qwen_zs_* model's default seed"
    )
    args = parser.parse_args()

    model_ids = list(schema.MODEL_IDS) if args.model == "all" else [args.model]

    for model_id in model_ids:
        t0 = time.time()
        if model_id == "kinematic":
            path = _run_kinematic(args.cache_dir, args.out_dir, args.limit)
        else:
            path = _run_qwen(model_id, args.cache_dir, args.out_dir, args.limit, args.seed)
        elapsed_s = time.time() - t0

        df = schema.read_predictions(path)
        summary = runner.summarize_run(df)
        print(f"=== {model_id}: wrote {path} in {elapsed_s:.1f}s ===")
        for key, value in summary.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
