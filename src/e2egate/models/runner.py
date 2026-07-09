"""runner.py -- model-agnostic orchestration for the Section 5
prediction runs: read every scenario in an eval cache, call a predictor
once per scenario, and write the resulting predictions parquet
(PLAN.md Section 5's "one shared schema" also means one shared loop,
so kinematic.py and qwen_zeroshot.py don't each reimplement "loop over
the cache, time it, write the parquet").

This module contains no RFS/metric-scoring, bucketing, or gate logic --
`summarize_run` reports only operational stats about a run itself
(failure rate, inference-time distribution), which is part of Section
5's own "definition of done" (failure rates + an inference-time table),
not Phase 3's job.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

from e2egate.data import cache as cache_mod
from e2egate.data.cache import ScenarioRecord
from e2egate.models import schema


class Predictor(Protocol):
    """The minimal interface run_predictor_on_cache needs: a stable
    `model_id` and a `predict_one(record) -> PredictionRow` method.
    kinematic.KinematicPredictor and qwen_zeroshot.QwenZeroShotRunner
    both satisfy this structurally (no inheritance required)."""

    model_id: str

    def predict_one(self, record: ScenarioRecord) -> schema.PredictionRow: ...


ProgressCallback = Callable[[int, int, schema.PredictionRow], None]


def run_predictor_on_cache(
    predictor: Predictor,
    cache_root: Path,
    predictions_root: Path,
    *,
    scenario_ids: Optional[Iterable[str]] = None,
    progress: Optional[ProgressCallback] = None,
) -> Path:
    """Run `predictor` over every scenario in `cache_root` (or just
    `scenario_ids`, if given -- used for smoke-testing on a small
    subset), in order, writing `<predictions_root>/<predictor.model_id>.parquet`.

    Every scenario_id gets exactly one row, success or failure (PLAN.md
    Section 5's never-drop-a-failure contract); this function does not
    catch exceptions raised by `predictor.predict_one` itself -- a
    predictor is responsible for its own failure_flag rows (see
    schema.failure_row), since only it knows what "malformed output"
    means for its model.
    """
    cache_root = Path(cache_root)
    ids = (
        list(scenario_ids)
        if scenario_ids is not None
        else cache_mod.list_scenario_ids(cache_root)
    )

    rows: list[schema.PredictionRow] = []
    for i, sid in enumerate(ids):
        record = cache_mod.read_scenario(cache_root, sid)
        row = predictor.predict_one(record)
        rows.append(row)
        if progress is not None:
            progress(i + 1, len(ids), row)

    out_path = schema.predictions_path(predictions_root, predictor.model_id)
    schema.write_predictions(out_path, rows)
    return out_path


def summarize_run(df) -> dict:
    """Operational summary of one run's predictions DataFrame: scenario
    count, failure rate, and the inference-time distribution (PLAN.md
    Section 5's "failure rates reported, an inference-time table"
    deliverable). Purely descriptive of the run -- no RFS, no buckets,
    no gate verdicts."""
    n = len(df)
    n_failures = int(df["failure_flag"].sum()) if n else 0
    summary = {
        "n_scenarios": n,
        "n_failures": n_failures,
        "failure_rate": (n_failures / n) if n else float("nan"),
        "inference_ms_mean": float(df["inference_ms"].mean()) if n else float("nan"),
        "inference_ms_median": float(df["inference_ms"].median()) if n else float("nan"),
        "inference_ms_p95": float(df["inference_ms"].quantile(0.95)) if n else float("nan"),
        "inference_ms_max": float(df["inference_ms"].max()) if n else float("nan"),
    }
    if n:
        model_ids = set(df["model_id"])
        config_hashes = set(df["model_config_hash"])
        seeds = set(df["seed"])
        summary["model_id"] = model_ids.pop() if len(model_ids) == 1 else sorted(model_ids)
        summary["model_config_hash"] = (
            config_hashes.pop() if len(config_hashes) == 1 else sorted(config_hashes)
        )
        summary["seed"] = seeds.pop() if len(seeds) == 1 else sorted(seeds)
    return summary
