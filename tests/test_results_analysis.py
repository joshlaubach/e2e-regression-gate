"""Results analysis (src/e2egate/results/analysis.py): small synthetic inputs."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT, SMALL_COUNTS
from e2egate.data import taxonomy
from e2egate.gate import decisions
from e2egate.results import analysis, loading
from e2egate.results.config import load_results_config

FORCE = {"E2E_EDA_FORCE_SYNTHETIC": "1"}


@pytest.fixture(scope="module")
def session():
    cfg = dataclasses.replace(
        load_results_config(REPO_ROOT / "configs" / "results.yaml"), synthetic_counts=SMALL_COUNTS
    )
    return loading.open_session(cfg, REPO_ROOT, environ=FORCE)


@pytest.fixture(scope="module")
def features(session):
    return analysis.scenario_features(session.index, session.cache_root)


def _scored(rfs, failed, clusters=None):
    n = len(rfs)
    return pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(n)],
            "cluster": clusters or ["A"] * n,
            "rfs": rfs,
            "failure_flag": failed,
        }
    )


def test_bootstrap_mean_ci_of_a_constant_is_that_constant():
    lo, hi = analysis.bootstrap_mean_ci([5.0] * 10, seed=1)

    assert (lo, hi) == (5.0, 5.0)


def test_bootstrap_mean_ci_is_deterministic_and_brackets_the_mean():
    x = np.arange(20, dtype=float)

    first = analysis.bootstrap_mean_ci(x, seed=3)
    second = analysis.bootstrap_mean_ci(x, seed=3)

    assert first == second
    assert first[0] < x.mean() < first[1]


def test_path_length_of_a_three_four_five_segment_is_five():
    assert analysis.path_length(np.array([[0.0, 0.0], [3.0, 4.0]])) == pytest.approx(5.0)


def test_summarize_reports_floor_share_and_parsed_only_mean():
    df = _scored([4.0, 8.0, 6.0, 4.0], [True, False, False, True])

    s = analysis.summarize(df)

    assert s["scenarios"] == 4
    assert s["mean RFS"] == pytest.approx(5.5)
    assert s["share at 4.0 floor"] == pytest.approx(0.5)
    assert s["parse failures"] == pytest.approx(0.5)
    assert s["mean RFS, parsed only"] == pytest.approx(7.0)


def test_summarize_parsed_only_mean_is_nan_when_everything_failed():
    s = analysis.summarize(_scored([4.0, 4.0], [True, True]))

    assert np.isnan(s["mean RFS, parsed only"])


def test_bucket_sizes_counts_every_canonical_bucket_including_empty_ones(session):
    sizes = analysis.bucket_sizes(session.index)

    assert list(sizes.index) == list(taxonomy.CLUSTERS)
    assert int(sizes.sum()) == len(session.index)
    assert sizes["Spotlight"] == 0


def test_bucket_table_covers_every_bucket_and_shares_sum_to_one(session):
    table = analysis.bucket_table(session.index)

    assert list(table.index) == list(taxonomy.CLUSTERS)
    assert table["n"].sum() == len(session.index)
    assert table["share"].sum() == pytest.approx(1.0)
    assert table.loc["Spotlight", "n"] == 0


def test_routing_mix_rows_sum_to_one_hundred_and_are_sorted_by_size(session):
    counts, pct = analysis.routing_mix(session.index)

    assert np.allclose(pct.sum(axis=1), 100.0)
    totals = counts.sum(axis=1).to_numpy()
    assert list(totals) == sorted(totals, reverse=True)


def test_scenario_features_has_one_row_and_one_path_per_scenario(session, features):
    feat, paths = features

    assert len(feat) == len(session.index)
    assert set(paths) == set(session.index["scenario_id"])
    assert {"gt_forward_m", "cv_miss_rater_m", "rater_spread_m", "n_raters"} <= set(feat.columns)
    first = paths[feat["scenario_id"].iloc[0]]
    assert first["gt"][0].tolist() == [0.0, 0.0]  # the future path starts at the origin
    assert len(first["raters"]) == int(feat["n_raters"].iloc[0])


def test_rater_scores_counts_every_rater_trajectory(features):
    feat, paths = features

    scores = analysis.rater_scores(feat, paths)

    assert len(scores) == int(feat["n_raters"].sum())


def test_pick_examples_takes_the_scenario_nearest_the_bucket_median_speed():
    feat = pd.DataFrame(
        {
            "scenario_id": ["a", "b", "c", "d"],
            "cluster": ["Intersection", "Intersection", "Intersection", "Cyclists"],
            "speed0": [1.0, 5.0, 20.0, 7.0],
        }
    )

    examples = analysis.pick_examples(feat)

    assert [(e.letter, e.bucket, e.scenario_id) for e in examples] == [
        ("A", "Intersection", "b"),
        ("B", "Cyclists", "d"),
    ]


def test_paired_frame_labels_the_four_failure_combinations():
    champ = _scored([8.0, 8.0, 4.0, 4.0], [False, False, True, True])
    cand = _scored([6.0, 4.0, 7.0, 4.0], [False, True, False, True])

    pair = analysis.paired_frame(champ, cand)

    assert list(pair["status"]) == list(analysis.STATUS_NAMES)
    assert list(pair["d"]) == [-2.0, -4.0, 3.0, 0.0]


def test_failure_rate_by_bucket_is_a_percentage_in_the_given_bucket_order():
    champ = _scored([8.0] * 4, [False, False, True, False], ["A", "A", "B", "B"])
    cand = _scored([8.0] * 4, [True, False, True, True], ["A", "A", "B", "B"])
    pair = analysis.paired_frame(champ, cand)

    rate = analysis.failure_rate_by_bucket(pair, ["B", "A", "Z"])

    assert list(rate.index) == ["B", "A"]  # buckets absent from the pairs are dropped
    assert rate.loc["B", "failure_flag_champion"] == pytest.approx(50.0)
    assert rate.loc["B", "failure_flag_candidate"] == pytest.approx(100.0)


def test_bucket_mean_cis_skips_buckets_with_fewer_than_two_scenarios():
    df = _scored([5.0, 7.0, 9.0], [False] * 3, ["A", "A", "B"])

    cis = analysis.bucket_mean_cis({"champion": df}, ["champion"], ["A", "B"], {"champion": "Champ"})

    assert list(cis["bucket"]) == ["A"]
    row = cis.iloc[0]
    assert (row["model"], row["n"], row["mean_rfs"]) == ("Champ", 2, 6.0)
    assert row["lo"] <= 6.0 <= row["hi"]


_CI_SCRIPT = """
import json
import pandas as pd
from e2egate.results import analysis

df = pd.DataFrame(
    {
        "scenario_id": [f"s{i}" for i in range(12)],
        "cluster": ["A"] * 6 + ["B"] * 6,
        "rfs": [4.0, 5.5, 6.0, 7.5, 8.0, 9.5, 4.0, 4.5, 6.5, 7.0, 8.5, 10.0],
    }
)
cis = analysis.bucket_mean_cis({"champion": df}, ["champion"], ["A", "B"], {"champion": "Champ"})
print(json.dumps(cis[["lo", "hi"]].values.tolist()))
"""


def _bucket_cis_in_fresh_process(hash_seed: str) -> list[list[float]]:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(REPO_ROOT / "src")}
    done = subprocess.run([sys.executable, "-c", _CI_SCRIPT], env=env, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_bucket_mean_cis_are_identical_across_python_hash_seeds():
    first = _bucket_cis_in_fresh_process("1")
    second = _bucket_cis_in_fresh_process("2")

    assert first == second


def test_bucket_mean_cis_change_with_the_seed_argument():
    df = _scored([4.0, 5.5, 6.0, 7.5, 8.0, 9.5], [False] * 6)
    args = ({"champion": df}, ["champion"], ["A"], {"champion": "Champ"})

    default = analysis.bucket_mean_cis(*args)
    again = analysis.bucket_mean_cis(*args)
    other = analysis.bucket_mean_cis(*args, seed=2026)

    assert default[["lo", "hi"]].equals(again[["lo", "hi"]])
    assert not default[["lo", "hi"]].equals(other[["lo", "hi"]])


def test_speed_quartile_cis_returns_one_row_per_role_and_bin(session):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"scenario_id": session.index["scenario_id"], "rfs": rng.uniform(4, 10, len(session.index))})

    labels, table = analysis.speed_quartile_cis({"champion": df}, session.index)

    assert len(labels) <= 4
    assert len(table) == len(labels)
    assert (table["lo"] <= table["mean"]).all()
    assert (table["mean"] <= table["hi"]).all()


def test_paired_summary_splits_both_parsed_from_everything():
    champ = _scored([8.0, 8.0, 4.0], [False, False, True])
    cand = _scored([6.0, 4.0, 7.0], [False, True, False])
    pair = analysis.paired_frame(champ, cand)

    ps = analysis.paired_summary(pair)

    assert list(ps.both) == [-2.0]
    assert len(ps.all_scenarios) == 3
    assert ps.ci_all[0] <= ps.all_scenarios.mean() <= ps.ci_all[1]


def test_interval_width_table_drops_no_test_groups_and_scales_by_root_n():
    table = pd.DataFrame(
        {
            "group": ["x", "y", "z"],
            "n": [4, 16, 3],
            "ci_lo": [-1.0, -0.5, 0.0],
            "ci_hi": [1.0, 0.5, 0.0],
            "verdict": [decisions.PASS, decisions.PASS, decisions.NO_TEST],
        }
    )

    tested, k = analysis.interval_width_table(table)

    assert list(tested["group"]) == ["x", "y"]
    assert list(tested["width"]) == [2.0, 1.0]
    assert k == pytest.approx(4.0)  # widths 2 and 1 times sqrt(n) 2 and 4 are both 4


def test_realistic_d_hits_the_requested_mean_and_the_three_point_swings():
    d = analysis.realistic_d(np.random.default_rng(0), 200_000, -0.5)

    assert d.mean() == pytest.approx(-0.5, abs=0.02)
    assert (d == 0.0).mean() == pytest.approx(analysis.P_ZERO, abs=0.01)
    assert {3.0, -3.0} <= set(d)


def test_false_pass_simulation_is_deterministic_and_reports_rates():
    kwargs = dict(delta=0.5, alpha=0.05, n_groups=12, sizes=(5, 30), reps=20, seed=0)

    first = analysis.false_pass_simulation(**kwargs)
    second = analysis.false_pass_simulation(**kwargs)

    assert list(first["n"]) == [5, 30]
    assert first.equals(second)
    assert first[["false_pass", "false_fail"]].to_numpy().min() >= 0.0
    assert first[["false_pass", "false_fail"]].to_numpy().max() <= 1.0


# --- illustration and decision (src/e2egate/results/{illustration,decision}.py) ---


@pytest.fixture(scope="module")
def illustration():
    from e2egate.gate.config import load_gate_config
    from e2egate.results import illustration as illustration_mod

    results_cfg = load_results_config(REPO_ROOT / "configs" / "results.yaml")
    gate_cfg = load_gate_config(REPO_ROOT / "configs" / "gate.yaml")
    return illustration_mod.build_illustration(results_cfg, gate_cfg), gate_cfg


def test_illustration_shows_every_verdict_and_blocks_on_the_degraded_bucket(illustration):
    shown, _ = illustration

    verdicts = set(shown.result.table["verdict"])
    by_group = dict(zip(shown.result.table["group"], shown.result.table["verdict"], strict=True))

    assert verdicts == {decisions.PASS, decisions.FAIL, decisions.INCONCLUSIVE, decisions.NO_TEST}
    assert by_group["Pedestrians"] == decisions.FAIL
    assert shown.result.ship_recommendation == decisions.NO_SHIP


def test_run_champion_vs_candidate_matches_a_direct_gate_call(illustration):
    from e2egate.results import decision

    shown, _ = illustration
    via_helper = decision.run_champion_vs_candidate(shown.champion, shown.candidate, shown.gate_cfg)
    direct = decisions.run_gate(shown.champion, shown.candidate, shown.gate_cfg, rng_seed=0)

    pd.testing.assert_frame_equal(via_helper.table, direct.table)
    assert via_helper.ship_recommendation == direct.ship_recommendation


def test_explain_decision_names_the_failing_group_and_the_parse_failure_split(illustration):
    from e2egate.results import decision

    shown, _ = illustration

    result = decision.explain_decision(shown.result, shown.gate_cfg, shown.champion, shown.candidate)

    assert result.recommendation == shown.result.ship_recommendation
    assert result.blocking_groups == tuple(shown.result.blocking_groups)
    text = " ".join(result.reasons)
    assert "Pedestrians is FAIL" in text
    assert "failed to parse" in text


def test_explain_decision_says_a_small_safety_bucket_is_under_the_pass_floor(illustration):
    from e2egate.results import decision

    shown, _ = illustration
    table = shown.result.table.copy().astype({"annotation": object})
    cyclists = table["group"] == "Cyclists"
    table.loc[cyclists, ["n", "verdict", "ci_lo", "ci_hi"]] = [20, decisions.INCONCLUSIVE, -0.10, 0.30]
    table.loc[cyclists, "annotation"] = decisions.ANNOTATION_PASS_N_TOO_SMALL
    hold = decisions.GateResult(table=table, ship_recommendation=decisions.HOLD, blocking_groups=["Cyclists"])

    result = decision.explain_decision(hold, shown.gate_cfg, shown.champion, shown.candidate)

    reason = next(r for r in result.reasons if r.startswith("Cyclists"))
    assert "its interval (-0.10 to +0.30) clears the margin, but n = 20 is under the PASS floor" in reason


def test_explain_decision_does_not_blame_the_floor_alone_when_the_interval_misses_the_margin(illustration):
    from e2egate.results import decision

    shown, _ = illustration
    table = shown.result.table.copy().astype({"annotation": object})
    cyclists = table["group"] == "Cyclists"
    table.loc[cyclists, ["n", "verdict", "ci_lo", "ci_hi"]] = [20, decisions.INCONCLUSIVE, -0.90, 0.30]
    table.loc[cyclists, "annotation"] = None
    hold = decisions.GateResult(table=table, ship_recommendation=decisions.HOLD, blocking_groups=["Cyclists"])

    result = decision.explain_decision(hold, shown.gate_cfg, shown.champion, shown.candidate)

    reason = next(r for r in result.reasons if r.startswith("Cyclists"))
    assert "(-0.90 to +0.30) does not clear the margin, and n = 20 is under the PASS floor" in reason
