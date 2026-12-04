"""Tests for the parse-failure classification (e2egate.results.parse_failures)."""

from __future__ import annotations

import pandas as pd
import pytest

from e2egate.data import disclosure
from e2egate.results import parse_failures as pf


def _answer(n_pairs: int, step: float = 5.0) -> str:
    """``n_pairs`` points moving straight ahead at ``step`` metres per second."""
    return ",".join(f"[{step * i:.2f},0.00]" for i in range(1, n_pairs + 1))


def _repeated(x: float = 0.0) -> str:
    return ",".join([f"[{x:.2f},0.00]"] * 5)


def _frame(answers: list[tuple[str, bool, float]]) -> pd.DataFrame:
    """Rows of (raw_text, failure_flag, ego speed)."""
    return pd.DataFrame(answers, columns=["raw_text", "failure_flag", "speed_mps"])


def _many(raw: str, failed: bool, speed: float, n: int) -> list[tuple[str, bool, float]]:
    return [(raw, failed, speed)] * n


def _background() -> list[tuple[str, bool, float]]:
    """Enough answers of every other class, in both speed bands, to publish a table."""
    kinds = ((_answer(5, 10.0), False, 20), (_repeated(), False, 10), (_answer(5) + ",", True, 10))
    return [row for speed in (0.0, 10.0) for raw, failed, n in kinds for row in _many(raw, failed, speed, n)]


@pytest.mark.parametrize(
    ("raw", "failed", "expected"),
    [
        (_answer(5), False, pf.PARSED_DISTINCT),
        (_repeated(), False, pf.PARSED_REPEATED),
        (_answer(6), True, pf.FAILED_SIX),
        (_answer(6) + ",", True, pf.FAILED_SIX),
        (_answer(5) + ",", True, pf.FAILED_OTHER),
        (_answer(12), True, pf.FAILED_OTHER),
        (_answer(3), True, pf.FAILED_OTHER),
        ("", True, pf.FAILED_OTHER),
        ("I cannot tell.", True, pf.FAILED_OTHER),
    ],
)
def test_classify_answer_names_the_shape_of_the_output(raw, failed, expected):
    assert pf.classify_answer(raw, failed) == expected


@pytest.mark.parametrize(("raw", "failed"), [(_answer(5), True), (_answer(6), False)])
def test_classify_answer_rejects_a_flag_the_parser_disagrees_with(raw, failed):
    with pytest.raises(ValueError, match="failure_flag"):
        pf.classify_answer(raw, failed)


def test_speed_table_pools_failure_shapes_and_totals_both_ways():
    frame = _frame(
        _many(_answer(5), False, 10.0, 7)
        + _many(_repeated(), False, 0.0, 8)
        + _many(_answer(6), True, 10.0, 6)
        + _many(_answer(5) + ",", True, 0.0, 9)
    )

    table = pf.speed_table(frame)

    assert list(table.index) == [*pf.SPEED_CLASSES, "Total"]
    assert table.loc["Total", "Total"] == 30
    assert table.loc[pf.PARSED_DISTINCT, pf.MOVING] == 7
    assert table.loc[pf.PARSED_REPEATED, pf.SLOW] == 8
    assert table.loc[pf.FAILED, pf.MOVING] == 6
    assert table.loc[pf.FAILED, "Total"] == 15


def test_shape_table_hides_small_counts_and_their_medians():
    frame = _frame(_background() + _many(_answer(6), True, 10.0, 2)).assign(tokens=60)

    table = pf.shape_table(frame)

    assert table.loc[pf.FAILED_SIX, "n"] == disclosure.HIDDEN
    assert table.loc[pf.FAILED_SIX, "median tokens"] == "-"
    assert table.loc["Total", "n"] == 82


def test_shape_table_has_no_token_column_without_token_counts():
    table = pf.shape_table(_frame(_background() + _many(_answer(6), True, 10.0, 8)))

    assert list(table.columns) == ["n"]


def test_alignment_table_compares_points_with_constant_speed():
    frame = _frame(_many(_answer(6, step=10.0), True, 10.0, 6) + _many(_repeated(10.0), False, 10.0, 5))
    shown = disclosure.suppress_counts(pf.speed_table(frame))

    table = pf.alignment_table(frame, shown)

    failed = table.loc[f"{pf.FAILED} (first five pairs)"]
    assert failed["median first point / (speed x 1 s)"] == "1.00"
    assert failed["median fifth point / (speed x 5 s)"] == "1.00"
    assert failed["fifth point within 10% of constant speed"] == "100.0%"
    assert table.loc[pf.PARSED_REPEATED, "median fifth point / (speed x 5 s)"] == "0.20"


@pytest.mark.parametrize("n_short", [0, 6])
def test_alignment_table_gives_no_statistics_it_cannot_publish(n_short):
    """No moving failures at all, or failures too short to have a fifth point."""
    frame = _frame(_background() + _many(_answer(3), True, 10.0, n_short))
    shown = disclosure.suppress_counts(pf.speed_table(frame))
    shown.loc[pf.FAILED, pf.MOVING] = disclosure.WITHHELD if n_short == 0 else shown.loc[pf.FAILED, pf.MOVING]

    row = pf.alignment_table(frame, shown).loc[f"{pf.FAILED} (first five pairs)"]

    assert set(row.drop("n")) == {"-"}


def test_render_report_is_ascii_and_never_prints_a_small_count():
    frame = _frame(_background() + _many(_answer(6), True, 10.0, 2)).assign(model_config_hash="abc123abc123def")

    text = pf.render_report({"champion": frame})

    assert text.isascii()
    assert "abc123abc123" in text
    assert "| failed: six pairs | <5 |" in text
    assert "median tokens" not in text  # no token counts were supplied
