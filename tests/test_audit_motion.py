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


_ACCEL = "implied acceleration beyond 12 m/s^2"


@pytest.mark.parametrize(
    ("damage", "check", "side_effects"),
    [
        (lambda a: a.ego.__setitem__((1, 3, 4), -2.0), "negative reported speed", ()),
        (lambda a: a.ego.__setitem__((1, 3, 4), 99.0), "reported speed above 45 m/s", ()),
        (
            lambda a: a.ego.__setitem__((2, 0, 1), np.nan),
            "NaN or missing value in ego history, future or rater scores",
            (),
        ),
        # A 5 km jump is also an impossible acceleration; those two are the only checks that fire.
        (
            lambda a: a.gt.__setitem__((3, 5, 1), 5000.0),
            "teleport: implied speed above 60 m/s between two steps",
            (_ACCEL,),
        ),
        # Moving the last history point off the origin also changes the last step's implied speed.
        (
            lambda a: a.ego.__setitem__((0, -1, 1), 3.0),
            "ego position at t = 0 more than 0.5 m from the origin",
            (_ACCEL,),
        ),
        (lambda a: a.score.__setitem__((4, 0), 11.0), "rater score outside [0, 10]", ()),
        (
            lambda a: a.rat_len.__setitem__((5, 1), 7),
            "a rater trajectory stops before the 5 s horizon (truncated)",
            (),
        ),
        (
            lambda a: a.rat_t_last.__setitem__((0, 0), 5.25),
            "a rater trajectory runs past the logged future (beyond 5.0 s)",
            (),
        ),
    ],
)
def test_each_injected_fault_is_counted_once_and_nothing_else_fires(
    hand_arrays, hand_index, audit_cfg, damage, check, side_effects
):
    damage(hand_arrays)
    motion = kinematics.compute_motion(hand_arrays, audit_cfg.motion, audit_cfg.maneuver.heading_window_steps)
    checks = _run(hand_arrays, motion, hand_index, audit_cfg)
    assert {name: v for name, v in checks.items() if v} == {check: 1, **dict.fromkeys(side_effects, 1)}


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
    # the best-scored rater (9) stays exact
    assert labels.rater_agreement(hand_arrays).top_is_closest.all()


def test_all_equal_scores_are_flagged_as_ties(hand_arrays):
    hand_arrays.score[:] = 7.0
    assert labels.rater_agreement(hand_arrays).tied.all()


def test_truncation_and_overrun_masks(hand_arrays):
    hand_arrays.rat_len[2, 2] = 4
    hand_arrays.rat_t_last[3, 0] = 5.25
    assert labels.truncated_mask(hand_arrays).sum() == 1
    assert labels.past_horizon_mask(hand_arrays, 1e-6).sum() == 1


def test_future_slices_start_at_the_first_purely_future_entry(hand_motion, hand_arrays):
    n_future = hand_arrays.n_future_steps
    assert hand_motion.v_future.shape[1] == n_future  # steps from t = 0 onward
    assert hand_motion.a_future.shape[1] == n_future - 1  # first one needs two future steps
    assert hand_motion.jerk_future.shape[1] == n_future - 2
    assert hand_motion.a_lateral_future.shape[1] == n_future - 1


def test_future_acceleration_ignores_the_history_to_future_transition(hand_motion):
    brake = 3  # cruises at 10 m/s, then brakes at 5 m/s^2 from t = 0
    # The acceleration across t = 0 mixes a history step (10 m/s) with the first future step
    # (9.375 m/s) and would read -2.5; the first purely future entry is the real -5.
    assert hand_motion.a_future[brake, 0] == pytest.approx(-5.0)


def test_a_scenario_with_missing_data_is_unknown_not_steady(hand_arrays, audit_cfg):
    hand_arrays.ego[1, :, 4] = np.nan  # no reported speed for the second scenario
    motion = kinematics.compute_motion(hand_arrays, audit_cfg.motion, audit_cfg.maneuver.heading_window_steps)
    found = kinematics.classify_maneuvers(hand_arrays, motion, audit_cfg.maneuver)
    assert found[1] == kinematics.UNKNOWN_LABEL == "unknown (missing data)"
    assert found[0] == "straight / steady"


def test_end_heading_is_the_plain_arctan2_of_the_last_window(hand_motion, hand_arrays, audit_cfg):
    w = audit_cfg.maneuver.heading_window_steps
    gt = hand_arrays.gt
    expected = np.arctan2(gt[:, -1, 2] - gt[:, -w - 1, 2], gt[:, -1, 1] - gt[:, -w - 1, 1])
    assert np.array_equal(hand_motion.end_heading_rad, expected)


def test_rater_ranking_ignores_tied_scores(hand_arrays):
    hand_arrays.score[0] = 7.0  # all tied: no top-rated path exists
    hand_arrays.score[1] = [9.0, 9.0, 4.0]  # the top score is shared
    agreement = labels.rater_agreement(hand_arrays)
    assert agreement.tied[0] and not agreement.ranked[0] and not agreement.top_is_closest[0]
    assert not agreement.ranked[1] and not agreement.top_is_closest[1]
    assert agreement.ranked[2:].all()


def test_rater_distance_uses_only_steps_every_rater_reached(hand_arrays):
    hand_arrays.rat[2, 0, 10:] = np.nan  # rater 0 stops after 10 steps
    hand_arrays.rat_len[2, 0] = 10
    hand_arrays.rat[2, 1, :10] += 4.0  # rater 1 is far away, but only over steps 0-9
    hand_arrays.rat[2, 1, 10:] += 100.0  # ... and wildly off after the shorter rater ended
    agreement = labels.rater_agreement(hand_arrays)
    expected = np.linalg.norm([4.0, 4.0])
    assert agreement.distance_m[2, 1] == pytest.approx(expected)  # the late steps are not compared


def test_a_scenario_without_scores_or_paths_is_handled_quietly(hand_arrays, recwarn):
    hand_arrays.score[3] = np.nan
    hand_arrays.rat[4] = np.nan
    hand_arrays.rat_len[4] = 0
    agreement = labels.rater_agreement(hand_arrays)
    assert not agreement.top_is_closest[3] and np.isnan(agreement.spread[3]) and not agreement.tied[3]
    assert np.isnan(agreement.distance_m[4]).all() and not agreement.top_is_closest[4]
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_a_missing_rater_is_not_truncated(hand_arrays):
    hand_arrays.rat_len[1, 2] = 0
    hand_arrays.rat_len[2, 0] = 4
    mask = labels.truncated_mask(hand_arrays)
    assert mask[2, 0] and not mask[1, 2] and mask.sum() == 1
