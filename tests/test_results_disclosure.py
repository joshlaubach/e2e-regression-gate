"""Results figures and prose must not reveal what the small-cell rule hides."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT
from e2egate.audit import tagging
from e2egate.data import disclosure
from e2egate.gate.decisions import FailureTransition
from e2egate.results import analysis, decision, plots
from e2egate.results.config import load_results_config

HIDDEN_LABELS = {disclosure.HIDDEN, disclosure.WITHHELD}
COUNTS = pd.DataFrame(
    {"GO_LEFT": [6, 1, 2, 0], "GO_RIGHT": [5, 3, 3, 0], "GO_STRAIGHT": [105, 67, 20, 20]},
    index=pd.Index(["Intersection", "Cyclists", "Special Vehicles", "Cut-ins"], name="cluster"),
)


@pytest.fixture(scope="module")
def cfg():
    return load_results_config(REPO_ROOT / "configs" / "results.yaml")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _audit_table() -> pd.DataFrame:
    """The audit notebook's suppressed version of the same cross-tab."""
    long = COUNTS.stack().rename_axis(["cluster", "routing"])
    rows = long.index.repeat(long.to_numpy()).to_frame(index=False)
    return disclosure.suppress_counts(tagging.cluster_by_routing(rows[["cluster"]], rows[["routing"]]))


def test_routing_percentages_hide_exactly_the_cells_the_audit_table_hides():
    pct, labels = analysis.shown_routing(COUNTS)

    audit = _audit_table().loc[COUNTS.index, COUNTS.columns]
    expected = audit.isin(HIDDEN_LABELS)
    assert expected.to_numpy().any()
    np.testing.assert_array_equal(pct.isna().to_numpy(), expected.to_numpy())
    np.testing.assert_array_equal(labels.to_numpy(), audit.where(expected, "").to_numpy())


def test_routing_heatmap_draws_no_value_or_colour_for_a_hidden_cell(cfg):
    pct, labels = analysis.shown_routing(COUNTS)

    fig = plots.routing_heatmap(COUNTS, COUNTS.div(COUNTS.sum(axis=1), axis=0) * 100, cfg, str)

    ax = fig.axes[0]
    mesh = np.ma.asarray(ax.collections[0].get_array()).reshape(COUNTS.shape)
    np.testing.assert_array_equal(np.ma.getmaskarray(mesh), pct.isna().to_numpy())
    cells = [t for t in ax.texts if t.get_transform() == ax.transData]
    drawn = {(int(t.get_position()[1]), int(t.get_position()[0])): t.get_text() for t in cells}
    for row, col in zip(*np.nonzero(pct.isna().to_numpy()), strict=True):
        assert drawn[(row, col)] == labels.iloc[row, col]


SIZES = pd.Series({"Intersection": 116, "Special Vehicles": 25, "Others": 22, "Construction": 15})
FAILED = pd.DataFrame(
    {"failure_flag_champion": [16, 2, 2, 3], "failure_flag_candidate": [36, 6, 4, 4]}, index=SIZES.index
)


def test_failure_percentages_are_withheld_for_small_counts():
    shown, _ = analysis.shown_failure_pct(FAILED.div(SIZES, axis=0) * 100, SIZES)

    small = (FAILED > 0) & (FAILED < disclosure.MIN_COUNT)
    assert shown.to_numpy()[small.to_numpy()].size > 0
    assert np.isnan(shown.to_numpy()[small.to_numpy()]).all()
    assert shown.loc["Intersection", "failure_flag_champion"] == pytest.approx(16 / 116 * 100)


def test_failures_plot_draws_no_point_for_a_hidden_count(cfg):
    fail_pct = FAILED.div(SIZES, axis=0) * 100
    shown, _ = analysis.shown_failure_pct(fail_pct, SIZES)

    # one bucket only, so there is nothing to pool it with
    fail_pct, sizes = fail_pct.loc[["Special Vehicles"]], SIZES.loc[["Special Vehicles"]]
    shown, _ = analysis.shown_failure_pct(fail_pct, sizes)

    fig = plots.failures_by_bucket_plot(fail_pct, sizes, cfg, str)

    champion, candidate = (c.get_offsets() for c in fig.axes[0].collections[1:3])
    for points, column in ((champion, "failure_flag_champion"), (candidate, "failure_flag_candidate")):
        assert len(points) == shown[column].notna().sum()
    assert any(disclosure.WITHHELD in t.get_text() for t in fig.axes[0].texts)  # one row: fail closed


def _transition(control_only: int) -> FailureTransition:
    return FailureTransition(
        both_parsed=318,
        control_only_failed=control_only,
        treatment_only_failed=89,
        both_failed=54,
        mean_d_both_parsed=0.023,
        overall_mean_d=-0.307,
        n_discordant=control_only + 89,
        binom_p=1e-12,
    )


def test_status_panel_prints_no_small_count(cfg):
    fig, ax = plt.subplots()

    plots._status_panel(ax, _transition(control_only=2), cfg, str)

    texts = [t.get_text() for t in ax.texts]
    assert disclosure.HIDDEN in texts
    assert "2" not in texts
    widths = [bar.get_width() for bar in ax.patches]
    assert 2 not in widths


def test_reliability_sentence_hides_a_small_failure_share():
    champion = pd.DataFrame({"failure_flag": [True] * 2 + [False] * 477})
    candidate = pd.DataFrame({"failure_flag": [True] * 143 + [False] * 336})

    text = decision._reliability_reason(champion, candidate, _transition(control_only=2))

    assert "0.4%" not in text
    assert f"against {disclosure.HIDDEN} for the champion" in text
    assert "29.9%" in text


def test_a_table_too_small_to_protect_is_withheld_entirely():
    counts = pd.DataFrame({"GO_LEFT": [1, 0], "GO_RIGHT": [9, 8]}, index=["Cyclists", "Cut-ins"])

    pct, labels = analysis.shown_routing(counts)

    assert pct.isna().to_numpy().all()
    assert (labels == disclosure.WITHHELD).to_numpy().all()


def test_buckets_with_a_small_failure_count_are_pooled_into_one_row():
    pct, sizes = analysis.pool_small_failures(FAILED.div(SIZES, axis=0) * 100, SIZES)

    pooled = "3 smaller buckets, pooled"
    assert list(pct.index) == ["Intersection", pooled]
    assert sizes[pooled] == 25 + 22 + 15
    assert pct.loc[pooled, "failure_flag_champion"] == pytest.approx(7 / 62 * 100)
    shown, _ = analysis.shown_failure_pct(pct, sizes)
    assert shown.notna().to_numpy().all()


def test_nothing_is_pooled_when_no_count_is_small():
    big = pd.DataFrame({"failure_flag_champion": [20, 30], "failure_flag_candidate": [40, 50]}, index=["a", "b"])
    sizes = pd.Series({"a": 100, "b": 100})

    pct, out_sizes = analysis.pool_small_failures(big.div(sizes, axis=0) * 100, sizes)

    assert list(pct.index) == ["a", "b"] and list(out_sizes) == [100, 100]
