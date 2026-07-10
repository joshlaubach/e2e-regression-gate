"""Tests for src/e2egate/models/kinematic.py: the Section 5 floor
baseline, including the PLAN.md risk-R11 heading guard."""

from __future__ import annotations

import math

import pytest

from e2egate.data.cache import EgoHistory, EgoStep, GroundTruthTrajectory, ScenarioRecord
from e2egate.models import kinematic, schema


def _step(t, heading, speed):
    # x/y are irrelevant to kinematic.py (only heading_rad/speed_mps and
    # t_offset_s/ordering matter), so keep them at a fixed placeholder.
    return EgoStep(t_offset_s=t, x=0.0, y=0.0, heading_rad=heading, speed_mps=speed)


def _ego(steps, routing_command="GO_STRAIGHT"):
    return EgoHistory(routing_command=routing_command, steps=tuple(steps))


def _record(ego, scenario_id="scn-1"):
    return ScenarioRecord(
        scenario_id=scenario_id,
        cluster="Others",
        source_shard="shard-000",
        cache_version="test-v1",
        ego=ego,
        gt_trajectory=GroundTruthTrajectory(waypoints=()),
        rater_trajectories=(),
        frames=(),
    )


# ---------------------------------------------------------------------------
# estimate_heading_and_yaw_rate
# ---------------------------------------------------------------------------


def test_heading_estimate_all_steps_below_threshold_is_degenerate_but_explicit():
    ego = _ego([_step(-0.5, 1.234, 0.05), _step(0.0, -2.5, 0.1)])
    est = kinematic.estimate_heading_and_yaw_rate(ego)
    assert est.n_good_steps == 0
    assert est.heading_rad == 0.0
    assert est.yaw_rate_rad_s == 0.0


def test_heading_estimate_single_good_step_has_zero_yaw_rate():
    ego = _ego([_step(-0.5, 0.05, 0.1), _step(0.0, 0.7, 5.0)])
    est = kinematic.estimate_heading_and_yaw_rate(ego)
    assert est.n_good_steps == 1
    assert est.heading_rad == 0.7
    assert est.yaw_rate_rad_s == 0.0


def test_heading_estimate_two_good_steps_computes_finite_difference_yaw_rate():
    # heading goes 0.2 -> 0.7 over 0.5s => yaw_rate = 1.0 rad/s
    ego = _ego(
        [
            _step(-0.5, 0.2, 5.0),
            _step(0.0, 0.7, 5.0),
        ]
    )
    est = kinematic.estimate_heading_and_yaw_rate(ego)
    assert est.n_good_steps == 2
    assert est.heading_rad == pytest.approx(0.7)
    assert est.yaw_rate_rad_s == pytest.approx(1.0)


def test_heading_estimate_wraps_angle_across_pi_seam():
    # heading goes from just below +pi to just above -pi: a naive
    # difference would look like it swung almost all the way around;
    # the true (wrapped) turn is small.
    near_pi = math.pi - 0.05
    near_neg_pi = -math.pi + 0.05
    ego = _ego(
        [
            _step(-0.25, near_pi, 5.0),
            _step(0.0, near_neg_pi, 5.0),
        ]
    )
    est = kinematic.estimate_heading_and_yaw_rate(ego)
    # true wrapped delta is +0.1 rad over 0.25s => yaw_rate = 0.4 rad/s
    assert est.yaw_rate_rad_s == pytest.approx(0.4, abs=1e-6)


def test_heading_estimate_r11_ignores_noisy_near_zero_speed_final_step():
    # PLAN.md risk R11: the t=0 step is nearly stationary and its
    # heading is arbitrary noise (simulating atan2(vel_y, vel_x) at
    # near-zero speed); the two prior steps were clearly moving with a
    # consistent heading. The estimate must come from those, not from
    # the noisy final sample.
    ego = _ego(
        [
            _step(-0.75, 0.10, 8.0),
            _step(-0.50, 0.30, 8.0),
            _step(-0.25, 5.9, 0.05),  # noisy heading, speed below threshold
            _step(0.0, -3.2, 0.02),  # noisy heading, speed below threshold
        ]
    )
    est = kinematic.estimate_heading_and_yaw_rate(ego)
    assert est.n_good_steps == 2
    assert est.heading_rad == pytest.approx(0.30)


def test_heading_estimate_raises_on_out_of_order_good_steps():
    # Deliberately violates cache.py's earliest-first contract to
    # exercise the defensive dt<=0 guard.
    ego = _ego([_step(0.0, 0.5, 5.0), _step(-0.25, 0.1, 5.0)])
    with pytest.raises(ValueError):
        kinematic.estimate_heading_and_yaw_rate(ego)


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------


def test_rollout_stationary_stays_at_origin():
    ego = _ego([_step(-0.25, 0.0, 0.0), _step(0.0, 0.0, 0.0)])
    waypoints = kinematic.rollout(ego)
    assert len(waypoints) == schema.FUTURE_STEPS
    for w in waypoints:
        assert w.x == pytest.approx(0.0)
        assert w.y == pytest.approx(0.0)


def test_rollout_straight_line_matches_constant_velocity():
    speed0 = 10.0
    ego = _ego([_step(-0.25, 0.0, speed0), _step(0.0, 0.0, speed0)])
    waypoints = kinematic.rollout(ego)
    for w in waypoints:
        assert w.x == pytest.approx(speed0 * w.t_offset_s, abs=1e-9)
        assert w.y == pytest.approx(0.0, abs=1e-9)


def test_rollout_per_step_displacement_matches_speed_regardless_of_curvature():
    # Constant-speed, constant-yaw-rate motion always covers speed0 *
    # step_s meters of arc length per step, no matter how much it
    # curves. This is true for the Euler-integrated rollout by construction
    # (each step's velocity vector has magnitude exactly speed0).
    speed0 = 6.0
    ego = _ego([_step(-0.25, 0.3, speed0), _step(0.0, 0.5, speed0)])
    waypoints = kinematic.rollout(ego)
    prev = (0.0, 0.0)
    expected_step = speed0 * schema.FUTURE_STEP_S
    for w in waypoints:
        dist = math.hypot(w.x - prev[0], w.y - prev[1])
        assert dist == pytest.approx(expected_step, abs=1e-9)
        prev = (w.x, w.y)


def test_rollout_output_offsets_match_schema_contract():
    ego = _ego([_step(-0.25, 0.0, 1.0), _step(0.0, 0.0, 1.0)])
    waypoints = kinematic.rollout(ego)
    assert tuple(w.t_offset_s for w in waypoints) == schema.FUTURE_OFFSETS


# ---------------------------------------------------------------------------
# predict_one / predict_all / KinematicPredictor
# ---------------------------------------------------------------------------


def test_predict_one_never_fails_and_matches_schema_contract():
    ego = _ego([_step(-0.25, 0.1, 3.0), _step(0.0, 0.15, 3.0)])
    record = _record(ego)
    row = kinematic.predict_one(record)
    assert row.model_id == kinematic.MODEL_ID
    assert row.failure_flag is False
    assert row.seed == 0
    assert len(row.waypoints) == schema.FUTURE_STEPS
    assert row.inference_ms >= 0.0
    assert row.raw_text == ""


def test_predict_all_covers_every_record_in_order():
    egos = [
        _ego([_step(-0.25, 0.0, 1.0), _step(0.0, 0.0, 1.0)]),
        _ego([_step(-0.25, 0.0, 2.0), _step(0.0, 0.0, 2.0)]),
    ]
    records = [_record(e, scenario_id=f"scn-{i}") for i, e in enumerate(egos)]
    rows = kinematic.predict_all(records)
    assert [r.scenario_id for r in rows] == ["scn-0", "scn-1"]


def test_kinematic_predictor_satisfies_runner_protocol():
    predictor = kinematic.KinematicPredictor()
    assert predictor.model_id == "kinematic"
    ego = _ego([_step(-0.25, 0.0, 1.0), _step(0.0, 0.0, 1.0)])
    row = predictor.predict_one(_record(ego))
    assert row.model_config_hash == schema.model_config_hash(kinematic.config_dict())


def test_config_hash_is_stable_across_predictor_instances():
    a = kinematic.KinematicPredictor()
    b = kinematic.KinematicPredictor()
    assert a._config_hash == b._config_hash
