"""Tests for src/e2egate/models/runner.py: the shared cache-loop and
run-summary helpers (PLAN.md Section 5). Uses a synthetic cache and a
trivial fake predictor -- no real model, no GPU, no RFS/gate logic."""

from __future__ import annotations

from e2egate.data import synthetic
from e2egate.data.cache import Waypoint
from e2egate.models import runner, schema


class _FakePredictor:
    """Deterministic stand-in for kinematic/qwen predictors: returns a
    fixed-shape success row for every scenario except one it always
    fails (so summarize_run has something non-trivial to report)."""

    model_id = "fake-model"

    def __init__(self, always_fail_scenario_id=None):
        self._config_hash = schema.model_config_hash({"model_id": self.model_id})
        self._always_fail_scenario_id = always_fail_scenario_id

    def predict_one(self, record) -> schema.PredictionRow:
        if record.scenario_id == self._always_fail_scenario_id:
            return schema.failure_row(
                scenario_id=record.scenario_id,
                model_id=self.model_id,
                model_config_hash_=self._config_hash,
                seed=0,
                inference_ms=1.0,
                raw_text="malformed",
            )
        waypoints = tuple(
            Waypoint(t_offset_s=t, x=0.0, y=0.0, z=0.0) for t in schema.FUTURE_OFFSETS
        )
        return schema.PredictionRow(
            scenario_id=record.scenario_id,
            model_id=self.model_id,
            model_config_hash=self._config_hash,
            seed=0,
            waypoints=waypoints,
            inference_ms=2.0,
            failure_flag=False,
            raw_text="",
        )


def test_run_predictor_on_cache_writes_one_row_per_scenario(tmp_path):
    cache_root = tmp_path / "cache"
    out_root = tmp_path / "predictions"
    synthetic.generate_synthetic_cache_total(cache_root, total_n=11, seed=0)

    predictor = _FakePredictor()
    out_path = runner.run_predictor_on_cache(predictor, cache_root, out_root)

    assert out_path == schema.predictions_path(out_root, "fake-model")
    df = schema.read_predictions(out_path)
    assert len(df) == 11
    assert (df["failure_flag"] == False).all()  # noqa: E712


def test_run_predictor_on_cache_respects_scenario_ids_subset(tmp_path):
    cache_root = tmp_path / "cache"
    out_root = tmp_path / "predictions"
    df_idx = synthetic.generate_synthetic_cache_total(cache_root, total_n=11, seed=0)
    subset = list(df_idx["scenario_id"].iloc[:3])

    predictor = _FakePredictor()
    out_path = runner.run_predictor_on_cache(
        predictor, cache_root, out_root, scenario_ids=subset
    )
    df = schema.read_predictions(out_path)
    assert set(df["scenario_id"]) == set(subset)
    assert len(df) == 3


def test_run_predictor_on_cache_calls_progress_callback_in_order(tmp_path):
    cache_root = tmp_path / "cache"
    out_root = tmp_path / "predictions"
    synthetic.generate_synthetic_cache_total(cache_root, total_n=4, seed=0)

    seen = []

    def _progress(i, n, row):
        seen.append((i, n, row.scenario_id))

    predictor = _FakePredictor()
    runner.run_predictor_on_cache(predictor, cache_root, out_root, progress=_progress)

    assert [s[0] for s in seen] == [1, 2, 3, 4]
    assert all(s[1] == 4 for s in seen)


def test_run_predictor_on_cache_never_drops_a_failure(tmp_path):
    cache_root = tmp_path / "cache"
    out_root = tmp_path / "predictions"
    df_idx = synthetic.generate_synthetic_cache_total(cache_root, total_n=5, seed=0)
    fail_id = df_idx["scenario_id"].iloc[0]

    predictor = _FakePredictor(always_fail_scenario_id=fail_id)
    out_path = runner.run_predictor_on_cache(predictor, cache_root, out_root)

    df = schema.read_predictions(out_path)
    assert len(df) == 5  # the failure still gets a row
    failed_row = df[df["scenario_id"] == fail_id].iloc[0]
    assert bool(failed_row["failure_flag"]) is True
    assert failed_row["waypoints_json"] == "[]"


def test_summarize_run_reports_failure_rate_and_inference_stats(tmp_path):
    cache_root = tmp_path / "cache"
    out_root = tmp_path / "predictions"
    df_idx = synthetic.generate_synthetic_cache_total(cache_root, total_n=4, seed=0)
    fail_id = df_idx["scenario_id"].iloc[0]

    predictor = _FakePredictor(always_fail_scenario_id=fail_id)
    out_path = runner.run_predictor_on_cache(predictor, cache_root, out_root)
    df = schema.read_predictions(out_path)

    summary = runner.summarize_run(df)
    assert summary["n_scenarios"] == 4
    assert summary["n_failures"] == 1
    assert summary["failure_rate"] == 0.25
    assert summary["inference_ms_mean"] > 0
    assert summary["model_id"] == "fake-model"


def test_summarize_run_empty_dataframe_is_not_an_error():
    df = schema.rows_to_dataframe([])
    summary = runner.summarize_run(df)
    assert summary["n_scenarios"] == 0
    assert summary["n_failures"] == 0
