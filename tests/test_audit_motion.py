"""Motion, manoeuvres, integrity checks and rater agreement on hand-built scenarios
whose answers are known by construction (see conftest.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from e2egate.audit import integrity, kinematics, labels


def test_constant_speed_gives_zero_acceleration_and_jerk(hand_motion):
    cruise = 0
    assert hand_motion.v_implied[cruise] == pytest.approx(10.0)
    assert np.abs(hand_motion.a_implied[cruise]).max() < 1e-9
    assert np.abs(hand_motion.jerk_implied[cruise]).max() < 1e-6
    assert hand_motion.speed0_mps[cruise] == 10.0
    assert hand_motion.path_length_m[cruise] == pytest.approx(50.0)  # 10 m/s for 5 s


def test_slice_lengths_cover_exactly_the_future(hand_motion, hand_arrays):
    n_future = hand_arrays.n_future_steps
    assert hand_motion.v_future.shape[1] == n_future
    assert hand_motion.a_future.shape[1] == n_future
    assert hand_motion.jerk_future.shape[1] == n_future
    assert hand_motion.a_lateral_future.shape[1] == n_future


def test_each_known_manoeuvre_is_recognised(hand_arrays, hand_motion, audit_cfg, hand_expected_maneuvers):
    found = kinematics.classify_maneuvers(hand_arrays, hand_motion, audit_cfg.maneuver)
    assert found.tolist() == hand_expected_maneuvers


def test_left_turn_heading_is_ninety_degrees_and_positive(hand_motion):
    left = 2
    assert hand_motion.end_heading_rad[left] == pytest.approx(np.pi / 2)


def test_short_paths_are_never_called_turns(hand_arrays, hand_motion, audit_cfg):
    # Squash the left-turn scenario's future to a few centimetres: heading is then noise.
    arrays = hand_arrays
    arrays.gt[2, :, 1:3] *= 0.001
    motion = kinematics.compute_motion(arrays, audit_cfg.motion, audit_cfg.maneuver.heading_window_steps)
    assert kinematics.classify_maneuvers(arrays, motion, audit_cfg.maneuver)[2] != "turns left"


def test_clean_scenarios_pass_every_integrity_check(hand_arrays, hand_motion, hand_index, audit_cfg):
    checks = _run(hand_arrays, hand_motion, hand_index, audit_cfg)
    assert {name: v for name, v in checks.items() if v} == {}


def _run(arrays, motion, index, cfg, frames=8):
    sequence = pd.Series(arrays.ids)
    return integrity.run_checks(arrays, motion, index, sequence, np.full(arrays.n, frames), 8, cfg.integrity)


@pytest.mark.parametrize(
    ("damage", "check"),
    [
        (lambda a: a.ego.__setitem__((1, 3, 4), -2.0), "negative reported speed"),
        (lambda a: a.ego.__setitem__((1, 3, 4), 99.0), "reported speed above 45 m/s"),
        (lambda a: a.ego.__setitem__((2, 0, 1), np.nan), "NaN or missing value in ego history, future or rater scores"),
        (lambda a: a.gt.__setitem__((3, 5, 1), 5000.0), "teleport: implied speed above 60 m/s between two steps"),
        (lambda a: a.ego.__setitem__((0, -1, 1), 3.0), "ego position at t = 0 more than 0.5 m from the origin"),
        (lambda a: a.score.__setitem__((4, 0), 11.0), "rater score outside [0, 10]"),
        (lambda a: a.rat_len.__setitem__((5, 1), 7), "a rater trajectory stops before the 5 s horizon (truncated)"),
        (
            lambda a: a.rat_t_last.__setitem__((0, 0), 5.25),
            "a rater trajectory runs past the logged future (beyond 5.0 s)",
        ),
    ],
)
def test_each_injected_fault_is_counted_once(hand_arrays, hand_motion, hand_index, audit_cfg, damage, check):
    damage(hand_arrays)
    motion = kinematics.compute_motion(hand_arrays, audit_cfg.motion, audit_cfg.maneuver.heading_window_steps)
    checks = _run(hand_arrays, motion, hand_index, audit_cfg)
    assert checks[check] == 1


def test_missing_camera_files_and_duplicates_are_counted(hand_arrays, hand_motion, hand_index, audit_cfg):
    checks = _run(hand_arrays, hand_motion, hand_index, audit_cfg, frames=7)
    assert checks["missing or extra camera files (not 8 per scenario)"] == hand_arrays.n
    duplicated = pd.concat([hand_index, hand_index.iloc[:1]], ignore_index=True)
    assert (
        integrity.run_checks(
            hand_arrays, hand_motion, duplicated, pd.Series(["a"] * 6), np.full(6, 8), 8, audit_cfg.integrity
        )["duplicate (sequence) shared by 2+ scenarios"]
        == 5
    )


def test_speed_unit_ratio_is_one_for_consistent_units(hand_arrays, audit_cfg):
    # The cruise scenario reports 10 m/s and moves 10 m/s; the others are filtered by speed.
    motion = kinematics.compute_motion(hand_arrays, audit_cfg.motion, audit_cfg.maneuver.heading_window_steps)
    ratio = integrity.speed_unit_ratio(motion, audit_cfg.integrity)
    assert ratio == pytest.approx(1.0, abs=0.01)


def test_raters_that_copy_the_future_agree_perfectly(hand_arrays):
    agreement = labels.rater_agreement(hand_arrays)
    assert np.allclose(agreement.distance_m, 0.0)
    assert not agreement.tied.any()  # scores 6, 8, 9
    assert agreement.spread.tolist() == [3.0] * 6


def test_top_rated_path_is_closest_when_the_best_rater_is_exact(hand_arrays):
    hand_arrays.rat[:, 0] += 5.0  # worst-scored rater moves 5 m away on both axes
    hand_arrays.rat[:, 1] += 3.0
    hand_arrays.rat[:, 2] += 0.0  # best-scored rater (9) stays exact
    assert labels.rater_agreement(hand_arrays).top_is_closest.all()


def test_all_equal_scores_are_flagged_as_ties(hand_arrays):
    hand_arrays.score[:] = 7.0
    assert labels.rater_agreement(hand_arrays).tied.all()


def test_truncation_and_overrun_masks(hand_arrays):
    hand_arrays.rat_len[2, 2] = 4
    hand_arrays.rat_t_last[3, 0] = 5.25
    assert labels.truncated_mask(hand_arrays).sum() == 1
    assert labels.past_horizon_mask(hand_arrays, 1e-6).sum() == 1
