"""Small-cell suppression for the data-audit notebook (src/e2egate/data/disclosure.py)."""

from __future__ import annotations

import pandas as pd

from e2egate.data import disclosure as d


def test_counts_below_threshold_are_hidden_including_zero():
    df = pd.DataFrame(
        {"Day": [104, 66, 19, 15], "Night": [12, 5, 1, 0]},
        index=["Intersection", "Cyclists", "Cut-ins", "Construction"],
    )
    out = d.suppress_counts(df)
    assert out.loc["Cut-ins", "Night"] == "<5"
    assert out.loc["Construction", "Night"] == "<5"
    assert out.loc["Cyclists", "Night"] == 5  # exactly at the threshold: shown
    assert out.loc["Intersection", "Day"] == 104


def test_single_hidden_cell_cannot_be_recovered_from_a_total():
    df = pd.DataFrame({"Day": [19, 30], "Night": [1, 12]}, index=["Cut-ins", "Cyclists"])
    df["Total"] = df.sum(axis=1)  # 20, 42
    out = d.suppress_counts(df)
    # Night hidden in the Cut-ins row; Day - Total would reveal it, so Day is hidden too.
    assert out.loc["Cut-ins", "Night"] == "<5"
    assert out.loc["Cut-ins", "Day"] == "withheld"  # hidden only as a neighbour: its true value is 19
    assert out.loc["Cut-ins", "Total"] == 20  # totals stay: Day and Night are both hidden
    assert out.loc["Cyclists", "Night"] == 12  # untouched row


def test_group_stats_hidden_below_five_and_extremes_below_twenty():
    df = pd.DataFrame(
        {"n": [3, 8, 40], "mean": [1.0, 2.0, 3.0], "min": [0.5, 1.5, 2.5], "max": [1.5, 2.5, 3.5]},
        index=["a", "b", "c"],
    )
    out = d.suppress_stats(df)
    assert list(out.loc["a"]) == ["<5"] * 4
    assert out.loc["b", "mean"] == 2.0
    assert out.loc["b", "min"] == "<20" and out.loc["b", "max"] == "<20"
    assert out.loc["c", "max"] == 3.5


def test_shown_writes_raw_then_returns_suppressed(tmp_path):
    df = pd.DataFrame({"x": [1, 50]}, index=["rare", "common"])
    out = d.shown(df, "tbl", kind="counts", raw_dir=tmp_path)
    assert out.loc["rare", "x"] == "<5"
    raw = pd.read_csv(tmp_path / "tbl.csv", index_col=0)
    assert raw.loc["rare", "x"] == 1  # the raw table keeps the true value


def test_shown_without_raw_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d.shown(pd.DataFrame({"x": [1]}), "tbl", kind="counts")
    assert not list(tmp_path.iterdir())


def test_input_is_not_mutated():
    df = pd.DataFrame({"x": [1, 50]})
    d.suppress_counts(df)
    assert df["x"].tolist() == [1, 50]


def test_frame_cells_are_cleared_but_figures_kept():
    nb = {
        "cells": [
            {"cell_type": "code", "metadata": {"tags": ["frames"]}, "outputs": [{"output_type": "display_data"}]},
            {"cell_type": "code", "metadata": {"tags": []}, "outputs": [{"output_type": "display_data"}]},
        ]
    }
    cleared = d.clear_frame_outputs(nb)
    assert cleared["cells"][0]["outputs"] == []
    assert len(cleared["cells"][1]["outputs"]) == 1
    assert len(nb["cells"][0]["outputs"]) == 1  # original untouched


def test_bad_count_label_keeps_a_clean_result_but_hides_one_to_four():
    assert d.bad_label(0) == "none found"
    assert d.bad_label(1) == "<5"
    assert d.bad_label(4) == "<5"
    assert d.bad_label(5) == "5"
    assert d.bad_label(212) == "212"


def test_hidden_cells_sum_cannot_be_recovered_below_the_threshold():
    # Construction-like row: left 1, right 0, straight 14, total 15. Hiding only the two
    # small cells would let a reader compute left + right = 15 - 14 = 1.
    df = pd.DataFrame({"L": [1, 6], "R": [0, 5], "S": [14, 105]}, index=["Construction", "Intersection"])
    df["Total"] = df.sum(axis=1)
    out = d.suppress_counts(df)
    assert out.loc["Construction", "S"] == "withheld"  # smallest shown neighbour hidden too
    assert out.loc["Construction", "Total"] == 15
    assert out.loc["Intersection", "S"] == 105  # hidden sum would be 11 >= 5: nothing extra


def test_column_totals_are_protected_the_same_way():
    df = pd.DataFrame({"a": [1, 14], "b": [20, 30]}, index=["x", "y"])
    df.loc["Total"] = df.sum()
    out = d.suppress_counts(df)
    assert out.loc["x", "a"] == "<5" and out.loc["y", "a"] == "withheld"
    assert out.loc["Total", "a"] == 15


def test_a_total_below_the_threshold_is_hidden_too():
    # Row (1, 2) with Total 3 would otherwise tell the reader the hidden cells sum to 3.
    df = pd.DataFrame({"a": [1, 50], "b": [2, 60]}, index=["x", "y"])
    df["Total"] = df.sum(axis=1)
    df.loc["Total"] = df.sum()
    out = d.suppress_counts(df)
    assert out.loc["x", "Total"] == "<5"
    assert out.loc["y", "Total"] == 110


def test_small_column_total_and_grand_total_are_hidden():
    df = pd.DataFrame({"a": [1, 2], "b": [50, 60]}, index=["x", "y"])
    df.loc["Total"] = df.sum()
    out = d.suppress_counts(df)
    assert out.loc["Total", "a"] == "<5"
    assert out.loc["Total", "b"] == 110


def test_unknown_kind_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        d.shown(pd.DataFrame({"x": [1]}), "t", kind="count")


def test_with_totals_adds_row_and_column_sums():
    out = d.with_totals(pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=["x", "y"]))
    assert out.loc["Total", "Total"] == 10
    assert out.loc["x", "Total"] == 4 and out.loc["Total", "b"] == 7


def test_prose_helpers_hide_one_to_four_but_state_zero():
    import numpy as np

    assert (d.count_text(0), d.count_text(3), d.count_text(5)) == ("none", "<5", "5")
    assert d.share_text(3, 100) == "<5" and d.share_text(50, 200) == "25.0%"
    assert d.mask_share_text(np.array([True] * 2 + [False] * 8)) == "<5"
    assert d.mask_share_text(np.array([True] * 5 + [False] * 15)) == "25.0%"
    assert d.mask_share_text(np.zeros(9, dtype=bool)) == "none"


def test_a_share_whose_complement_is_small_is_hidden_too():
    # 98 of 100 shown as 98.0% would reveal that only 2 scenarios are the other group.
    assert d.share_text(98, 100) == "nearly all"
    assert d.share_text(96, 100) == "nearly all"
    assert d.share_text(95, 100) == "95.0%"
    assert d.share_text(100, 100) == "100.0%"  # nothing is left over to name


def test_mask_share_text_hides_a_small_complement():
    import numpy as np

    assert d.mask_share_text(np.array([True] * 97 + [False] * 3)) == "nearly all"
    assert d.mask_share_text(np.ones(30, dtype=bool)) == "100.0%"
