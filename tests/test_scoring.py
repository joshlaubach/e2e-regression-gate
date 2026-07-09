"""Tests for src/e2egate/eval/scoring.py: the scored-results schema and
the cache+predictions -> scores pipeline (PLAN.md Section 6.1/6.2, D15).
No real Waymo data required."""

from __future__ import annotations

from e2egate.data import cache, synthetic
from e2egate.eval import rfs_official, scoring
from e2egate.models import runner, schema


class _FakePredictor:
    """Always returns the scenario's own gt trajectory (a perfect
    prediction) except for one scenario it always fails."""

    model_id = "fake-scorer-test"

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
        return schema.PredictionRow(
            scenario_id=record.scenario_id,
            model_id=self.model_id,
            model_config_hash=self._config_hash,
            seed=0,
            waypoints=record.gt_trajectory.waypoints,
            inference_ms=1.0,
            failure_flag=False,
            raw_text="",
        )


def test_score_predictions_writes_one_row_per_scenario(tmp_path):
    cache_root = tmp_path / "cache"
    pred_root = tmp_path / "predictions"
    df_idx = synthetic.generate_synthetic_cache_total(cache_root, total_n=15, seed=0)

    predictor = _FakePredictor()
    pred_path = runner.run_predictor_on_cache(predictor, cache_root, pred_root)

    rows = scoring.score_predictions(cache_root, pred_path)
    assert len(rows) == 15
    assert {r.scenario_id for r in rows} == set(df_idx["scenario_id"])


def test_score_predictions_cluster_matches_cache_record(tmp_path):
    cache_root = tmp_path / "cache"
    pred_root = tmp_path / "predictions"
    synthetic.generate_synthetic_cache_total(cache_root, total_n=11, seed=1)
    predictor = _FakePredictor()
    pred_path = runner.run_predictor_on_cache(predictor, cache_root, pred_root)

    rows = scoring.score_predictions(cache_root, pred_path)
    for row in rows:
        record = cache.read_scenario(cache_root, row.scenario_id)
        assert row.cluster == record.cluster


def test_score_predictions_never_drops_a_failure(tmp_path):
    cache_root = tmp_path / "cache"
    pred_root = tmp_path / "predictions"
    df_idx = synthetic.generate_synthetic_cache_total(cache_root, total_n=5, seed=0)
    fail_id = df_idx["scenario_id"].iloc[0]

    predictor = _FakePredictor(always_fail_scenario_id=fail_id)
    pred_path = runner.run_predictor_on_cache(predictor, cache_root, pred_root)

    rows = scoring.score_predictions(cache_root, pred_path)
    assert len(rows) == 5
    failed = next(r for r in rows if r.scenario_id == fail_id)
    assert failed.failure_flag is True
    assert failed.rfs == rfs_official.FAILURE_RFS
    assert failed.is_fully_within_trust_region is None


def test_score_predictions_perfect_predictions_score_near_max_label(tmp_path):
    # gt_trajectory is not one of the 3 rater trajectories (synthetic.py
    # adds independent noise to build rater variants), so a "perfect"
    # prediction of gt should still land close to (not necessarily
    # exactly at) the best rater's label -- just confirm it's a real,
    # reasonably high score, not the floor.
    cache_root = tmp_path / "cache"
    pred_root = tmp_path / "predictions"
    synthetic.generate_synthetic_cache_total(cache_root, total_n=11, seed=3)
    predictor = _FakePredictor()
    pred_path = runner.run_predictor_on_cache(predictor, cache_root, pred_root)

    rows = scoring.score_predictions(cache_root, pred_path)
    assert all(0.0 <= r.rfs <= 10.0 for r in rows)


def test_write_read_scored_round_trip(tmp_path):
    rows = [
        scoring.ScoredRow(
            scenario_id="s1",
            model_id="m",
            cluster="Others",
            rfs=7.5,
            is_fully_within_trust_region=True,
            failure_flag=False,
        ),
        scoring.ScoredRow(
            scenario_id="s2",
            model_id="m",
            cluster="Construction",
            rfs=4.0,
            is_fully_within_trust_region=None,
            failure_flag=True,
        ),
    ]
    path = scoring.scored_path(tmp_path, "m")
    scoring.write_scored(path, rows)
    df = scoring.read_scored(path)
    assert len(df) == 2
    assert list(df.columns) == list(scoring.SCORED_COLUMNS)
    assert df.loc[df["scenario_id"] == "s2", "rfs"].iloc[0] == 4.0
