"""Tests for the keep-first-five comparison (docs/keep_first_five_rule.md)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from e2egate.data import disclosure
from e2egate.gate.config import load_gate_config
from e2egate.models import qwen_zeroshot, schema
from e2egate.results import keep_first_five as kf

_GATE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gate.yaml"


def _answer(n_pairs: int) -> str:
    return ",".join(f"[{5.0 * i:.2f},0.00]" for i in range(1, n_pairs + 1))


def _prediction(sid: str, raw: str) -> schema.PredictionRow:
    pairs = qwen_zeroshot.parse_waypoint_text(raw)
    if pairs is None:
        return schema.failure_row(sid, "qwen_zs_bf16", "hash", 0, 1.0, raw)
    return schema.PredictionRow(sid, "qwen_zs_bf16", "hash", 0, qwen_zeroshot.upsample_to_4hz(pairs), 1.0, False, raw)


def _predictions(*answers: str) -> pd.DataFrame:
    return schema.rows_to_dataframe([_prediction(f"s{i}", raw) for i, raw in enumerate(answers)])


def test_keep_first_five_recovers_a_six_pair_answer_from_its_first_five():
    predictions = _predictions(_answer(6))

    repaired, recovered = kf.keep_first_five(predictions)

    row = schema.dataframe_to_rows(repaired)[0]
    assert recovered == {"s0"}
    assert not row.failure_flag
    assert row.waypoints == qwen_zeroshot.upsample_to_4hz(qwen_zeroshot.parse_waypoint_text(_answer(5)))
    assert row.raw_text == _answer(6)


@pytest.mark.parametrize("raw", [_answer(5) + ",", _answer(7), _answer(6) + ",[1.0,", "no idea", _answer(5)])
def test_keep_first_five_leaves_every_other_answer_alone(raw):
    predictions = _predictions(raw)

    repaired, recovered = kf.keep_first_five(predictions)

    assert recovered == set()
    pd.testing.assert_frame_equal(repaired, predictions)


def test_keep_first_five_does_not_modify_its_input_and_stays_valid():
    predictions = _predictions(_answer(6), _answer(5))
    before = predictions.copy()

    repaired, _ = kf.keep_first_five(predictions)

    pd.testing.assert_frame_equal(predictions, before)
    assert schema.validate_predictions(repaired) == []


def _scored(model: str, rfs: list[float], failed: list[bool]) -> pd.DataFrame:
    n = len(rfs)
    return pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(n)],
            "model_id": model,
            "cluster": ["Intersection" if i % 2 else "Construction" for i in range(n)],
            "rfs": rfs,
            "is_fully_within_trust_region": None,
            "failure_flag": failed,
        }
    )


def _index(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(n)],
            "ego_speed_mps": [float(i % 9) for i in range(n)],
            "routing_command": ["GO_STRAIGHT" if i % 3 else "GO_LEFT" for i in range(n)],
        }
    )


def _run(n: int = 80, still_failing: int = 8) -> kf.Comparison:
    """Candidate fails on the first 40 strictly; the rule recovers all but ``still_failing``."""
    champion = _scored("champ", [6.0 + (i % 3) * 0.1 for i in range(n)], [i >= n - 10 for i in range(n)])
    strict = _scored("cand", [4.0 if i < 40 else 6.0 for i in range(n)], [i < 40 for i in range(n)])
    ruled = _scored(
        "cand", [4.0 if i < still_failing else 6.0 for i in range(n)], [i < still_failing for i in range(n)]
    )
    return kf.Comparison(
        strict={"champion": champion, "candidate": strict},
        ruled={"champion": champion, "candidate": ruled},
        recovered={"champion": set(), "candidate": {f"s{i}" for i in range(still_failing, 40)}},
        index=_index(n),
        config=load_gate_config(_GATE_CONFIG),
    )


def test_model_table_reports_failures_and_means_before_and_after():
    table = kf.model_table(_run())

    assert table.loc["candidate", "parse failures, strict"] == "40"
    assert table.loc["candidate", "parse failures, rule"] == "8"
    assert table.loc["champion", "recovered"] == "none"


def test_model_table_refuses_a_remainder_that_names_a_few_scenarios():
    with pytest.raises(disclosure.SuppressionError):
        kf.model_table(_run(still_failing=3))


def test_group_table_gives_no_statistics_for_an_untested_group():
    table = kf.group_table(_run())

    assert table.loc["Spotlight", "n"] == "none"
    assert table.loc["Spotlight", "strict difference"] == "-"
    assert table.loc["Overall", "rule difference"] != "-"


def test_status_section_withholds_the_cross_tab_when_a_cell_is_small():
    run = _run(still_failing=8)  # champion fails the last 10 only, so "both failed" is empty

    published = kf.status_lines(run, "rule", {"champion": run.ruled["champion"], "candidate": run.ruled["candidate"]})
    overlap = _scored("cand", [6.0] * 80, [i >= 78 for i in range(80)])  # 2 fail under both
    hidden = kf.status_lines(run, "rule", {"champion": run.ruled["champion"], "candidate": overlap})

    assert "sign test" in "\n".join(published)
    assert "sign test" not in "\n".join(hidden)
    assert "not published" in "\n".join(hidden)


def test_render_report_is_ascii_and_names_the_rule_file():
    text = kf.render_report(_run())

    assert text.isascii()
    assert "keep_first_five_rule.md" in text
    assert "## Every group" in text
