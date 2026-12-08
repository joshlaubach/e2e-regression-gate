"""Tests for src/e2egate/eval/rfs.py and rfs_official.py (PLAN.md Section
6.1, D15): the from-scratch reimplementation must agree with the
vendored oracle everywhere, since agreement is the whole point of having
two independent implementations. No real Waymo data required: all
cases use the seeded synthetic generator or hand-built fixtures."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from e2egate.data import cache, synthetic
from e2egate.data.cache import (
    EgoHistory,
    EgoStep,
    GroundTruthTrajectory,
    RaterTrajectory,
    ScenarioRecord,
    Waypoint,
)
from e2egate.eval import rfs, rfs_official
from e2egate.models import schema

TOLERANCE = 1e-6
REPO_ROOT = Path(__file__).resolve().parents[1]
VENDORED_SCORER = REPO_ROOT / "src" / "e2egate" / "eval" / "_vendor" / "rater_feedback_utils.py"
# sha256 of the vendored scorer as committed in f72f15c (2026-07-09), line endings normalized to LF.
VENDORED_SCORER_SHA256 = "d03526cd7dc9e5cabf1c9a24f9e26e0f31d5600b018eea2ebd62ace9e8fef23c"

_OFFSETS = tuple(round(0.25 * k, 2) for k in range(1, 21))


def _straight(scale: float = 1.0, y: float = 0.0) -> tuple[Waypoint, ...]:
    return tuple(Waypoint(t_offset_s=t, x=t * scale, y=y, z=0.0) for t in _OFFSETS)


def _make_record(
    scenario_id: str,
    rater_trajectories: tuple[RaterTrajectory, ...],
    speed_mps: float = 5.0,
) -> ScenarioRecord:
    ego = EgoHistory(
        routing_command="GO_STRAIGHT",
        steps=(EgoStep(t_offset_s=0.0, x=0.0, y=0.0, heading_rad=0.0, speed_mps=speed_mps),),
    )
    return ScenarioRecord(
        scenario_id=scenario_id,
        cluster="Others",
        source_shard="s",
        cache_version="synthetic-v1",
        ego=ego,
        gt_trajectory=GroundTruthTrajectory(waypoints=_straight()),
        rater_trajectories=rater_trajectories,
    )


def _make_prediction(scenario_id: str, waypoints: tuple[Waypoint, ...]) -> schema.PredictionRow:
    return schema.PredictionRow(
        scenario_id=scenario_id,
        model_id="test",
        model_config_hash="x",
        seed=0,
        waypoints=waypoints,
        inference_ms=1.0,
        failure_flag=False,
        raw_text="",
    )


def _both_score(record: ScenarioRecord, prediction: schema.PredictionRow):
    ours = rfs.score(prediction.waypoints, record.rater_trajectories, record.ego.speed_at_t0_mps)
    oracle = rfs_official.score_one(record, prediction)
    return ours, oracle


# ---------------------------------------------------------------------------
# Cross-check against the vendored oracle: synthetic scenarios
# ---------------------------------------------------------------------------


def test_agrees_with_oracle_using_gt_trajectory_as_prediction(tmp_path):
    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=44, seed=0)
    for sid in df["scenario_id"]:
        record = cache.read_scenario(tmp_path, sid)
        prediction = _make_prediction(sid, record.gt_trajectory.waypoints)
        ours, oracle = _both_score(record, prediction)
        assert ours.rfs == pytest.approx(oracle.rfs, abs=TOLERANCE), sid
        assert ours.is_fully_within_trust_region == oracle.is_fully_within_trust_region, sid


def test_agrees_with_oracle_using_rater_trajectory_as_prediction(tmp_path):
    # Using a rater's own trajectory as the "prediction" should score
    # exactly that rater's own label and be fully within trust region.
    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=22, seed=1)
    for sid in df["scenario_id"]:
        record = cache.read_scenario(tmp_path, sid)
        prediction = _make_prediction(sid, record.rater_trajectories[0].waypoints)
        ours, oracle = _both_score(record, prediction)
        assert ours.rfs == pytest.approx(oracle.rfs, abs=TOLERANCE), sid
        assert ours.is_fully_within_trust_region is True
        assert oracle.is_fully_within_trust_region is True


@pytest.mark.parametrize("noise_scale", [0.0, 0.1, 2.0, 10.0])
def test_agrees_with_oracle_across_noise_levels(tmp_path, noise_scale):
    import numpy as np

    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=55, seed=2)
    rng = np.random.default_rng(42)
    for sid in df["scenario_id"]:
        record = cache.read_scenario(tmp_path, sid)
        base = record.rater_trajectories[0].waypoints
        pred_wps = tuple(
            Waypoint(
                t_offset_s=w.t_offset_s,
                x=w.x + rng.normal(0, noise_scale),
                y=w.y + rng.normal(0, noise_scale),
                z=0.0,
            )
            for w in base
        )
        prediction = _make_prediction(sid, pred_wps)
        ours, oracle = _both_score(record, prediction)
        assert ours.rfs == pytest.approx(oracle.rfs, abs=TOLERANCE), sid
        assert ours.is_fully_within_trust_region == oracle.is_fully_within_trust_region, sid


def test_agrees_with_oracle_on_stationary_scenarios(tmp_path):
    # Forces at least one speed=0 scenario (R11-adjacent: heading/direction
    # degeneracy at zero displacement is exactly what _lng_lat_directions'
    # carry-forward logic exists for).
    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=110, seed=0)
    stationary_ids = df.loc[df["ego_speed_mps"] == 0.0, "scenario_id"]
    assert len(stationary_ids) > 0, "fixture assumption: some stationary scenario exists"
    for sid in stationary_ids:
        record = cache.read_scenario(tmp_path, sid)
        prediction = _make_prediction(sid, record.gt_trajectory.waypoints)
        ours, oracle = _both_score(record, prediction)
        assert ours.rfs == pytest.approx(oracle.rfs, abs=TOLERANCE), sid


# ---------------------------------------------------------------------------
# Adversarial / hand-built cases
# ---------------------------------------------------------------------------


def test_low_label_in_trust_region_is_not_floored_to_four():
    """D15's corrected semantics: exactly matching a rater who gave a LOW
    score must NOT be floored up to 4 just because that rater exists."""
    pred_wps = _straight(1.0)
    low_rater = RaterTrajectory(score=1.0, waypoints=_straight(1.0))
    far_raters = tuple(RaterTrajectory(score=9.0, waypoints=_straight(1.0, y=10.0)) for _ in range(2))
    record = _make_record("low-label", (low_rater,) + far_raters)
    prediction = _make_prediction("low-label", pred_wps)

    ours, oracle = _both_score(record, prediction)
    assert ours.rfs == pytest.approx(1.0, abs=TOLERANCE)
    assert oracle.rfs == pytest.approx(1.0, abs=TOLERANCE)
    assert ours.is_fully_within_trust_region is True
    assert oracle.is_fully_within_trust_region is True


def test_fully_outside_trust_region_is_floored_to_four():
    pred_wps = _straight(1.0)
    far_raters = tuple(RaterTrajectory(score=9.0, waypoints=_straight(1.0, y=100.0)) for _ in range(3))
    record = _make_record("far-away", far_raters)
    prediction = _make_prediction("far-away", pred_wps)

    ours, oracle = _both_score(record, prediction)
    assert ours.rfs == pytest.approx(4.0, abs=TOLERANCE)
    assert oracle.rfs == pytest.approx(4.0, abs=TOLERANCE)
    assert ours.is_fully_within_trust_region is False
    assert oracle.is_fully_within_trust_region is False


def test_exact_match_to_all_three_raters_scores_the_max_label():
    pred_wps = _straight(1.0)
    raters = (
        RaterTrajectory(score=8.0, waypoints=_straight(1.0)),
        RaterTrajectory(score=7.0, waypoints=_straight(1.0)),
        RaterTrajectory(score=9.0, waypoints=_straight(1.0)),
    )
    record = _make_record("triple-match", raters)
    prediction = _make_prediction("triple-match", pred_wps)

    ours, oracle = _both_score(record, prediction)
    assert ours.rfs == pytest.approx(9.0, abs=TOLERANCE)
    assert oracle.rfs == pytest.approx(9.0, abs=TOLERANCE)


def test_speed_scaling_widens_trust_region_at_higher_speed():
    # Same lateral offset; at low speed the 3s lat threshold is
    # 1.0 * 0.5 = 0.5m (tighter), at high speed it is 1.0 * 1.0 = 1.0m
    # (looser). 0.7m clears the fast threshold but not the slow one, at
    # both checkpoints (5s threshold is looser still: 1.8 * scale).
    pred_wps = _straight(1.0, y=0.7)  # 0.7m lateral offset at every timestep
    rater = RaterTrajectory(score=6.0, waypoints=_straight(1.0, y=0.0))
    others = tuple(RaterTrajectory(score=6.0, waypoints=_straight(1.0, y=0.0)) for _ in range(2))

    slow_record = _make_record("slow", (rater,) + others, speed_mps=0.0)
    fast_record = _make_record("fast", (rater,) + others, speed_mps=20.0)
    prediction_slow = _make_prediction("slow", pred_wps)
    prediction_fast = _make_prediction("fast", pred_wps)

    ours_slow, oracle_slow = _both_score(slow_record, prediction_slow)
    ours_fast, oracle_fast = _both_score(fast_record, prediction_fast)

    assert ours_slow.is_fully_within_trust_region is False  # 0.7 > 1.0*0.5 lat threshold at 3s
    assert ours_fast.is_fully_within_trust_region is True  # 0.7 < 1.0*1.0 lat threshold at 3s
    assert oracle_slow.is_fully_within_trust_region is False
    assert oracle_fast.is_fully_within_trust_region is True
    assert ours_slow.rfs == pytest.approx(oracle_slow.rfs, abs=TOLERANCE)
    assert ours_fast.rfs == pytest.approx(oracle_fast.rfs, abs=TOLERANCE)


# ---------------------------------------------------------------------------
# Failure-row policy (rfs_official.score_one)
# ---------------------------------------------------------------------------


def test_failure_row_scores_exactly_the_floor_without_touching_waypoints():
    record = _make_record(
        "failed",
        (RaterTrajectory(score=9.0, waypoints=_straight(1.0)),) * 3,
    )
    failure = schema.failure_row(
        scenario_id="failed",
        model_id="test",
        model_config_hash_="x",
        seed=0,
        inference_ms=1.0,
        raw_text="garbage",
    )
    result = rfs_official.score_one(record, failure)
    assert result.rfs == rfs_official.FAILURE_RFS
    assert result.is_fully_within_trust_region is None


def test_score_one_rejects_scenario_id_mismatch():
    record = _make_record("a", (RaterTrajectory(score=9.0, waypoints=_straight(1.0)),) * 3)
    prediction = _make_prediction("b", _straight(1.0))
    with pytest.raises(ValueError):
        rfs_official.score_one(record, prediction)


def test_score_one_rejects_scenario_with_no_rater_trajectories():
    record = _make_record("no-raters", ())
    prediction = _make_prediction("no-raters", _straight(1.0))
    with pytest.raises(ValueError):
        rfs_official.score_one(record, prediction)


# ---------------------------------------------------------------------------
# Input validation (rfs.score)
# ---------------------------------------------------------------------------


def test_score_rejects_empty_rater_trajectories():
    with pytest.raises(rfs.RfsInputError):
        rfs.score(_straight(1.0), (), 5.0)


def test_score_rejects_too_short_prediction():
    short = _straight(1.0)[:10]
    raters = (RaterTrajectory(score=9.0, waypoints=_straight(1.0)),)
    with pytest.raises(rfs.RfsInputError):
        rfs.score(short, raters, 5.0)


def test_score_rejects_too_short_rater_trajectory():
    raters = (RaterTrajectory(score=9.0, waypoints=_straight(1.0)[:10]),)
    with pytest.raises(rfs.RfsInputError):
        rfs.score(_straight(1.0), raters, 5.0)


def test_vendored_scorer_is_byte_identical_to_the_pinned_copy():
    """Pins the vendored scorer (fetched 2026-07-05; its header says it is unmodified below the
    header) to the hash of the copy first committed: any edit, committed or not, fails here. It
    does not by itself prove equality with upstream."""
    working_lf = VENDORED_SCORER.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(working_lf).hexdigest() == VENDORED_SCORER_SHA256
