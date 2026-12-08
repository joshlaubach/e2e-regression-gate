"""Small-cell suppression for the data-audit notebook (src/e2egate/data/disclosure.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from e2egate.data import disclosure as d


def test_counts_one_to_four_are_hidden_but_zero_is_shown():
    df = pd.DataFrame(
        {"Day": [104, 66, 19, 15], "Night": [12, 5, 1, 0]},
        index=["Intersection", "Cyclists", "Cut-ins", "Construction"],
    )
    out = d.suppress_counts(df)
    assert out.loc["Cut-ins", "Night"] == "<5"
    assert out.loc["Construction", "Night"] == 0  # an empty cell points at no scene
    assert out.loc["Cyclists", "Night"] == 5  # exactly at the threshold: shown
    assert out.loc["Intersection", "Day"] == 104


def test_a_zero_neighbour_is_never_withheld():
    # Hiding a 0 cannot change what subtraction recovers, so the larger neighbour goes.
    df = pd.DataFrame({"L": [1, 6], "R": [0, 5], "S": [14, 105]}, index=["Construction", "Intersection"])
    df["Total"] = df.sum(axis=1)
    out = d.suppress_counts(df)
    assert out.loc["Construction", "R"] == 0
    assert out.loc["Construction", "S"] == "withheld"


def test_a_zero_count_row_does_not_withhold_its_neighbours():
    # The bucket table: an empty type next to a small but public one.
    df = pd.DataFrame({"n": [116, 15, 0]}, index=["Intersection", "Construction", "Spotlight"])
    df.loc["Total"] = df.sum()
    out = d.suppress_counts(df)
    assert out.loc["Spotlight", "n"] == 0
    assert out.loc["Construction", "n"] == 15


def _pins_down_a_small_count(out: pd.DataFrame, df: pd.DataFrame) -> bool:
    """An independent reader. Variables are the inner cells only (totals are their sums);
    every published value is a constraint, "<5" means 1-4 and "withheld" means 0 or at
    least 5. True if some "<5" cell can take only one value."""
    rows = [r for r in df.index if r != "Total"]
    cols = [c for c in df.columns if c != "Total"]
    n, big = len(rows) * len(cols), float(df.loc[rows, cols].to_numpy().sum()) + 1
    cells = [(r, c) for r in df.index for c in df.columns]
    withheld = [cell for cell in cells if out.loc[cell] == "withheld"]

    def sum_of(r, c):
        v = np.zeros(n + len(withheld))
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                v[i * len(cols) + j] = (r in (row, "Total")) and (c in (col, "Total"))
        return v

    matrix, low, high = [], [], []
    for cell in cells:
        v, shown = sum_of(*cell), out.loc[cell]
        if shown == "<5":
            matrix.append(v), low.append(1), high.append(4)
        elif shown == "withheld":
            z = np.zeros_like(v)
            z[n + withheld.index(cell)] = 1
            matrix.append(v - 5 * z), low.append(0), high.append(np.inf)
            matrix.append(v - big * z), low.append(-np.inf), high.append(0)
        else:
            matrix.append(v), low.append(df.loc[cell]), high.append(df.loc[cell])
    bounds = Bounds(0, [big] * n + [1] * len(withheld))
    for cell in cells:
        if out.loc[cell] != "<5":
            continue
        ends = []
        for sign in (1, -1):
            res = milp(
                sign * sum_of(*cell),
                constraints=LinearConstraint(np.array(matrix), low, high),
                integrality=np.ones(n + len(withheld)),
                bounds=bounds,
            )
            assert res.success, res.message
            ends.append(round(sign * res.fun))
        if ends[0] == ends[1]:
            return True
    return False


def test_zeros_cannot_expose_a_count_through_several_marginals():
    # Rows 0+1 total 13 and columns 0+1 total 12. With the zeros shown, the difference is
    # exactly the hidden 1 in row 0, column 2, although no single line gives it away.
    df = d.with_totals(pd.DataFrame([[3, 3, 1, 0], [3, 3, 0, 0], [0, 0, 3, 3], [0, 0, 3, 3]]))
    try:
        out = d.suppress_counts(df)
    except d.SuppressionError:
        return  # refusing to publish is safe
    assert not _pins_down_a_small_count(out, df)


def test_two_hidden_cells_with_a_forced_sum_are_protected():
    # 48 - 40 = 8 = 4 + 4: showing the 40 would leave both "<5" cells only one value.
    df = d.with_totals(pd.DataFrame({"a": [4, 20], "b": [4, 20], "c": [40, 20]}, index=["x", "y"]))
    out = d.suppress_counts(df)
    assert not _pins_down_a_small_count(out, df)


def test_a_chain_through_two_lines_is_closed():
    # The real dark-scene table before this fix: the dark column shows all but 8, and
    # Others' row (22 - 17) gives 5 of those 8, so Cut-ins dark = 3 was recoverable.
    df = pd.DataFrame(
        {"dark": [3, 5, 40], "not dark": [17, 17, 76]},
        index=["Cut-ins", "Others", "Intersection"],
    )
    df = d.with_totals(df)
    out = d.suppress_counts(df)
    assert out.loc["Cut-ins", "dark"] == "<5"
    assert out.loc["Cut-ins", "Total"] == 20  # totals are never withheld
    assert not _pins_down_a_small_count(out, df)


def test_a_small_total_the_other_totals_give_away_is_refused():
    # Row x totals 3; grand total 113 minus y's 110 gives it back, and totals are never
    # withheld (they are printed elsewhere), so the caller must merge the small row.
    df = d.with_totals(pd.DataFrame({"a": [1, 50], "b": [2, 60]}, index=["x", "y"]))
    with pytest.raises(d.SuppressionError):
        d.suppress_counts(df)


def _maximal_suppression(df: pd.DataFrame) -> pd.DataFrame:
    """The most that could ever be hidden: every inner cell, plus totals of 1 to 4."""
    out = df.astype(object).copy()
    for r in df.index:
        for c in df.columns:
            small = 0 < df.loc[r, c] < d.MIN_COUNT
            if small:
                out.loc[r, c] = "<5"
            elif r != "Total" and c != "Total":
                out.loc[r, c] = "withheld"
    return out


def test_random_tables_never_leak_and_refuse_only_when_nothing_would_help():
    # Arrange: tables of 1-4 rows/columns, heavy in zeros and small counts.
    rng = np.random.default_rng(0)
    published = 0
    for _ in range(250):
        shape = rng.integers(1, 5, size=2)
        raw = rng.choice([0, 1, 2, 3, 4, 5, 8, 15, 40], size=shape)
        df = d.with_totals(pd.DataFrame(raw, index=[f"r{i}" for i in range(shape[0])]))
        margins = pd.concat([df["Total"], df.loc["Total"]])
        # Act
        try:
            out = d.suppress_counts(df)
        except d.SuppressionError:
            # Assert: a refusal needs a total of 1 to 4, or totals that pin a count
            # even with everything else hidden.
            small_total = ((margins > 0) & (margins < d.MIN_COUNT)).any()
            assert small_total or _pins_down_a_small_count(_maximal_suppression(df), df), df
            continue
        # Assert
        published += 1
        assert not _pins_down_a_small_count(out, df), df
    assert published > 100  # the audit must not pass by refusing everything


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


def test_an_empty_group_keeps_its_zero_and_its_labels():
    # A group with no scenarios has no statistics to protect; "<5" would misstate it.
    df = pd.DataFrame({"n": [0, 40], "mean": [np.nan, 3.0], "verdict": ["NO-TEST", "PASS"]}, index=["a", "b"])
    out = d.suppress_stats(df)
    assert out.loc["a", "n"] == 0
    assert out.loc["a", "verdict"] == "NO-TEST"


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
            {"cell_type": "code", "metadata": {"tags": ["scenario-level"]}, "outputs": [{"output_type": "x"}]},
        ]
    }
    cleared = d.clear_frame_outputs(nb)
    assert cleared["cells"][0]["outputs"] == []
    assert len(cleared["cells"][1]["outputs"]) == 1
    assert cleared["cells"][2]["outputs"] == []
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
