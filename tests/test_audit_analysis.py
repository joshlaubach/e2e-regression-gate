"""Tags and tables, PCA/outliers, intraclass correlation and bootstrap
(src/e2egate/audit/tagging.py, mining.py, resampling.py)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from e2egate.audit import kinematics, mining, resampling, tagging
from e2egate.data import taxonomy


def _front(n: int, bright, glare, detail) -> pd.DataFrame:
    return pd.DataFrame({"bright": bright, "glare": glare, "detail": detail, "contrast": np.ones(n)}, index=range(n))


@pytest.fixture
def hand_tags(hand_arrays, hand_motion, hand_index, audit_cfg):
    maneuvers = kinematics.classify_maneuvers(hand_arrays, hand_motion, audit_cfg.maneuver)
    front = _front(6, [20, 200, 200, 200, 200, 200], [0, 0, 0, 0.9, 0, 0], [500, 500, 50, 500, 500, 500])
    return tagging.scenario_tags(front, hand_motion, maneuvers, hand_index, audit_cfg.tags)


def test_tags_follow_the_documented_thresholds(hand_tags):
    assert hand_tags["dark_scene"].tolist() == [True, False, False, False, False, False]
    assert hand_tags["glare_scene"].tolist() == [False, False, False, True, False, False]
    assert hand_tags["low_detail_front"].tolist() == [False, False, True, False, False, False]
    assert hand_tags["stationary"].tolist() == [False, True, False, False, True, False]
    assert hand_tags["turning"].tolist() == [False, False, True, False, False, False]
    assert hand_tags["hard_braking"].tolist() == [False, False, False, True, False, False]  # 5 m/s^2 brake
    assert hand_tags["cluster"].tolist()[0] == "Intersection"


def test_missing_front_image_is_an_error(hand_motion, hand_index, audit_cfg):
    front = _front(5, [100] * 5, [0] * 5, [100] * 5)
    with pytest.raises(ValueError, match="front-camera image"):
        tagging.scenario_tags(front, hand_motion, np.array(["x"] * 6), hand_index, audit_cfg.tags)


def test_cooccurrence_is_symmetric_and_its_diagonal_is_the_prevalence(hand_tags):
    co = tagging.cooccurrence(hand_tags)
    prevalence = tagging.tag_prevalence(hand_tags)["scenarios"]
    assert (co.to_numpy() == co.to_numpy().T).all()
    assert (np.diag(co.to_numpy()) == prevalence.to_numpy()).all()


def test_cross_tabs_carry_totals_that_add_up(hand_tags, hand_index):
    meta = hand_index.assign(routing=["GO_STRAIGHT"] * 3 + ["GO_LEFT"] * 3).set_index("scenario_id")
    route = tagging.cluster_by_routing(hand_index, meta)
    assert route.loc["Total", "Total"] == 6
    assert route.loc["Cyclists", "Total"] == 2
    dark = tagging.cluster_by_dark(hand_tags)
    assert dark.loc["Total", "Total"] == 6 and dark.loc["Total", "dark"] == 1
    both = tagging.cluster_dark_and_glare(hand_tags)
    assert list(both.index) == list(taxonomy.CLUSTERS) and both["dark and glare"].sum() == 0


def test_bucket_tables_hide_small_counts_and_keep_raw_exact(hand_index):
    counts = tagging.bucket_counts(hand_index)
    raw, shown = tagging.bucket_tables(counts, 6)
    assert raw.loc["Cyclists", "scenarios"] == 2 and raw.loc["Cyclists", "share_pct"] == 33.3
    assert shown.loc["Cyclists", "scenarios"] == "<5"
    assert shown.loc["Cyclists", "share_pct"] == "<5 scenarios"
    assert list(counts.index) == list(taxonomy.CLUSTERS)


def _blob(seed=0, n=60, d=9):
    return np.random.default_rng(seed).normal(size=(n, d))


def test_pca_variance_sums_to_one_and_axes_are_orthonormal(audit_cfg):
    space = mining.build_feature_space(_blob(), audit_cfg.mining)
    assert space.explained_variance_ratio.sum() == pytest.approx(1.0)
    assert np.allclose(space.components @ space.components.T, np.eye(9), atol=1e-9)
    assert space.pc.shape == (60, 9)


def test_a_planted_outlier_is_flagged_and_a_duplicate_pair_is_counted(audit_cfg):
    features = _blob()
    features[7] = 50.0  # far from everything
    features[20] = features[21]  # an exact duplicate pair
    space = mining.build_feature_space(features, audit_cfg.mining)
    assert space.outlier[7]
    assert space.outlier.sum() <= 2  # top 2% of 60 scenarios
    assert space.near_duplicate_pairs >= 1


def test_constant_feature_columns_do_not_break_z_scoring(audit_cfg):
    features = _blob()
    features[:, 3] = 4.0
    space = mining.build_feature_space(features, audit_cfg.mining)
    assert np.isfinite(space.z).all() and (space.z[:, 3] == 0).all()


def test_leading_features_names_the_dominant_axis():
    features = np.zeros((30, 9))
    features[:, 0] = np.linspace(-1, 1, 30) * 100
    features[:, 2] = np.linspace(-1, 1, 30) * 100
    space = mining.FeatureSpace(
        z=features,
        pc=features,
        components=np.eye(9)[[0, 2, 1, 3, 4, 5, 6, 7, 8]],
        explained_variance_ratio=np.full(9, 1 / 9),
        outlier=np.zeros(30, bool),
        near_duplicate_pairs=0,
    )
    assert mining.leading_features(space).index[0] == mining.FEATURE_NAMES[0]


def test_icc_is_high_for_clustered_values_and_near_zero_for_independent_ones():
    groups = np.repeat(np.arange(20), 5)
    clustered = np.repeat(np.random.default_rng(0).normal(size=20), 5) + np.random.default_rng(1).normal(0, 0.05, 100)
    independent = np.random.default_rng(2).normal(size=100)
    high, size = resampling.intraclass_correlation(clustered, groups, 2)
    low, _ = resampling.intraclass_correlation(independent, groups, 2)
    assert high > 0.9 and size == 5
    assert low < 0.15


def test_icc_with_fewer_than_two_groups_is_zero():
    values = np.arange(6, dtype=float)
    assert resampling.intraclass_correlation(values, np.zeros(6), 2) == (0.0, 6.0)
    assert resampling.intraclass_correlation(values, np.arange(6), 2)[0] == 0.0  # all groups too small


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    cluster = pd.Series(["Cyclists"] * 30 + ["Intersection"] * 30)
    sequence = pd.Series([f"s{i}" for i in range(60)])
    values = np.random.default_rng(0).normal(5, 1, 60)
    run = lambda: resampling.group_mean_intervals(  # noqa: E731
        values, cluster, sequence, 500, (2.5, 97.5), np.random.default_rng(1)
    )
    first, second = run(), run()
    pd.testing.assert_frame_equal(first, second)
    row = first.loc["Cyclists"]
    assert row["ci_low"] <= row["mean speed (m/s)"] <= row["ci_high"]
    assert row["n"] == 30
    assert first.loc["Spotlight", "n"] == 0 and np.isnan(first.loc["Spotlight", "ci_low"])


def test_bootstrap_resamples_whole_sequences_so_correlated_scenarios_widen_the_interval():
    cluster = pd.Series(["Cyclists"] * 40)
    values = np.repeat(np.random.default_rng(0).normal(5, 2, 10), 4)  # 10 sequences x 4 identical scenarios
    independent = resampling.group_mean_intervals(
        values, cluster, pd.Series([f"s{i}" for i in range(40)]), 2000, (2.5, 97.5), np.random.default_rng(3)
    ).loc["Cyclists"]
    grouped = resampling.group_mean_intervals(
        values, cluster, pd.Series([f"s{i // 4}" for i in range(40)]), 2000, (2.5, 97.5), np.random.default_rng(3)
    ).loc["Cyclists"]
    width = lambda row: row["ci_high"] - row["ci_low"]  # noqa: E731
    assert width(grouped) > 1.3 * width(independent)  # 4 identical scenarios per sequence: about 2x wider


def test_bootstrap_drops_missing_values_instead_of_returning_nan():
    cluster = pd.Series(["Cyclists"] * 30)
    sequence = pd.Series([f"s{i}" for i in range(30)])
    values = np.random.default_rng(0).normal(5, 1, 30)
    values[:4] = np.nan
    row = resampling.group_mean_intervals(values, cluster, sequence, 300, (2.5, 97.5), np.random.default_rng(1)).loc[
        "Cyclists"
    ]
    assert row["n"] == 26
    assert np.isfinite([row["mean speed (m/s)"], row["ci_low"], row["ci_high"]]).all()


def test_icc_of_constant_values_is_zero_not_nan():
    values = np.full(20, 3.0)
    groups = np.repeat(np.arange(4), 5)
    assert resampling.intraclass_correlation(values, groups, 2) == (0.0, 5.0)


def test_icc_with_single_member_groups_is_zero_not_a_division_error():
    values = np.arange(6, dtype=float)
    assert resampling.intraclass_correlation(values, np.arange(6), 1)[0] == 0.0


@pytest.mark.parametrize("k", [0, 60])
def test_knn_neighbors_outside_the_data_is_a_clear_error(audit_cfg, k):
    cfg = dataclasses.replace(audit_cfg.mining, knn_neighbors=k)
    with pytest.raises(ValueError, match="knn_neighbors"):
        mining.build_feature_space(_blob(), cfg)


def test_bucket_total_row_triggers_secondary_suppression():
    # 4 hidden + 20 shown + total 24: the shown 20 would let a reader recover 24 - 20 = 4.
    counts = pd.Series({c: 0 for c in taxonomy.CLUSTERS})
    counts["Cyclists"], counts["Pedestrians"], counts["Others"] = 4, 20, 100
    raw, shown = tagging.bucket_tables(counts, 124)
    assert shown.loc["Cyclists", "scenarios"] == "<5"
    assert shown.loc["Pedestrians", "scenarios"] == "withheld"  # else the hidden 4 is 124 - 120
    assert shown.loc["Total", "scenarios"] == 124


def test_withheld_bucket_hides_its_share_too():
    counts = pd.Series({c: 0 for c in taxonomy.CLUSTERS})
    counts["Cyclists"], counts["Pedestrians"] = 4, 10  # total 14: 14 - 10 = 4 would be recoverable
    _, shown = tagging.bucket_tables(counts, 14)
    assert shown.loc["Pedestrians", "scenarios"] == "withheld"
    assert shown.loc["Pedestrians", "share_pct"] == "withheld"
    assert raw_share_not_leaked(shown)


def raw_share_not_leaked(shown: pd.DataFrame) -> bool:
    hidden = shown["scenarios"].isin(["<5", "withheld"])
    return not shown.loc[hidden, "share_pct"].str.fullmatch(r"\d+(\.\d+)?").any()
