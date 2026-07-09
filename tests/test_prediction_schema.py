"""Tests for src/e2egate/models/schema.py: the Phase-2 prediction
schema contract (PLAN.md Section 5). Not the data-cache index schema
(see tests/test_schema.py for that, frozen by Phase 1)."""

from __future__ import annotations

from typing import Optional

import pytest

from e2egate.data.cache import Waypoint
from e2egate.models import schema


def _make_waypoints(n: Optional[int] = None) -> tuple:
    offsets = schema.FUTURE_OFFSETS if n is None else schema.FUTURE_OFFSETS[:n]
    return tuple(
        Waypoint(t_offset_s=t, x=float(i), y=float(i) * 0.5, z=0.0)
        for i, t in enumerate(offsets)
    )


# ---------------------------------------------------------------------------
# model_config_hash
# ---------------------------------------------------------------------------


def test_model_config_hash_is_deterministic():
    config = {"model_id": "kinematic", "a": 1, "b": [1, 2, 3]}
    assert schema.model_config_hash(config) == schema.model_config_hash(config)


def test_model_config_hash_ignores_key_order():
    a = {"x": 1, "y": 2}
    b = {"y": 2, "x": 1}
    assert schema.model_config_hash(a) == schema.model_config_hash(b)


def test_model_config_hash_differs_for_different_configs():
    a = schema.model_config_hash({"seed": 0})
    b = schema.model_config_hash({"seed": 1})
    assert a != b


# ---------------------------------------------------------------------------
# waypoints_to_json / waypoints_from_json round trip
# ---------------------------------------------------------------------------


def test_waypoints_json_round_trip():
    waypoints = _make_waypoints()
    raw = schema.waypoints_to_json(waypoints)
    back = schema.waypoints_from_json(raw)
    assert back == waypoints


def test_waypoints_json_empty_round_trip():
    assert schema.waypoints_to_json(()) == "[]"
    assert schema.waypoints_from_json("[]") == ()


def test_waypoints_from_json_rejects_non_json():
    with pytest.raises(ValueError):
        schema.waypoints_from_json("not json")


def test_waypoints_from_json_rejects_wrong_shape():
    with pytest.raises(ValueError):
        schema.waypoints_from_json("[[1, 2, 3]]")  # only 3 elements, need 4


def test_waypoints_from_json_rejects_non_list():
    with pytest.raises(ValueError):
        schema.waypoints_from_json('{"not": "a list"}')


# ---------------------------------------------------------------------------
# PredictionRow / failure_row
# ---------------------------------------------------------------------------


def test_failure_row_has_empty_waypoints_and_flag_set():
    row = schema.failure_row(
        scenario_id="scn-1",
        model_id="qwen_zs_bf16",
        model_config_hash_="abc123",
        seed=0,
        inference_ms=12.3,
        raw_text="garbage output",
    )
    assert row.failure_flag is True
    assert row.waypoints == ()
    assert row.raw_text == "garbage output"  # never blanked out


# ---------------------------------------------------------------------------
# rows_to_dataframe / dataframe_to_rows / write / read
# ---------------------------------------------------------------------------


def _make_row(scenario_id="scn-1", failure=False):
    if failure:
        return schema.failure_row(
            scenario_id=scenario_id,
            model_id="qwen_zs_bf16",
            model_config_hash_="hash1",
            seed=0,
            inference_ms=5.0,
            raw_text="unparseable",
        )
    return schema.PredictionRow(
        scenario_id=scenario_id,
        model_id="kinematic",
        model_config_hash="hash1",
        seed=0,
        waypoints=_make_waypoints(),
        inference_ms=1.5,
        failure_flag=False,
        raw_text="",
    )


def test_rows_to_dataframe_columns_and_dtypes():
    df = schema.rows_to_dataframe([_make_row()])
    assert list(df.columns) == list(schema.PREDICTION_COLUMNS)
    assert df["failure_flag"].dtype == bool


def test_rows_to_dataframe_empty_preserves_columns():
    df = schema.rows_to_dataframe([])
    assert list(df.columns) == list(schema.PREDICTION_COLUMNS)
    assert len(df) == 0


def test_dataframe_to_rows_round_trip():
    rows = [_make_row("scn-1"), _make_row("scn-2", failure=True)]
    df = schema.rows_to_dataframe(rows)
    back = schema.dataframe_to_rows(df)
    assert back == rows


def test_write_read_predictions_round_trip(tmp_path):
    rows = [_make_row("scn-1"), _make_row("scn-2", failure=True)]
    path = schema.predictions_path(tmp_path, "kinematic")
    schema.write_predictions(path, rows)

    df = schema.read_predictions(path)
    assert len(df) == 2
    back = schema.dataframe_to_rows(df)
    assert back == rows


def test_read_predictions_missing_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        schema.read_predictions(tmp_path / "does-not-exist.parquet")


def test_predictions_path_contract(tmp_path):
    path = schema.predictions_path(tmp_path, "qwen_zs_int4")
    assert path == tmp_path / "qwen_zs_int4.parquet"


# ---------------------------------------------------------------------------
# validate_predictions
# ---------------------------------------------------------------------------


def test_validate_predictions_clean_case_has_no_issues():
    rows = [_make_row("scn-1"), _make_row("scn-2")]
    df = schema.rows_to_dataframe(rows)
    issues = schema.validate_predictions(df, expected_scenario_ids=["scn-1", "scn-2"])
    assert issues == []


def test_validate_predictions_catches_missing_scenario():
    rows = [_make_row("scn-1")]
    df = schema.rows_to_dataframe(rows)
    issues = schema.validate_predictions(df, expected_scenario_ids=["scn-1", "scn-2"])
    assert any(i.scenario_id == "scn-2" and i.field == "scenario_id" for i in issues)


def test_validate_predictions_catches_unexpected_scenario():
    rows = [_make_row("scn-1"), _make_row("scn-extra")]
    df = schema.rows_to_dataframe(rows)
    issues = schema.validate_predictions(df, expected_scenario_ids=["scn-1"])
    assert any(i.scenario_id == "scn-extra" for i in issues)


def test_validate_predictions_catches_duplicate_scenario():
    rows = [_make_row("scn-1"), _make_row("scn-1")]
    df = schema.rows_to_dataframe(rows)
    issues = schema.validate_predictions(df, expected_scenario_ids=["scn-1"])
    assert any("exactly 1 row" in i.message for i in issues)


def test_validate_predictions_catches_success_row_with_wrong_waypoint_count():
    row = schema.PredictionRow(
        scenario_id="scn-1",
        model_id="kinematic",
        model_config_hash="hash1",
        seed=0,
        waypoints=_make_waypoints(n=5),  # not 20 -- and not a failure row
        inference_ms=1.0,
        failure_flag=False,
        raw_text="",
    )
    df = schema.rows_to_dataframe([row])
    issues = schema.validate_predictions(df)
    assert any(i.field == "waypoints_json" for i in issues)


def test_validate_predictions_catches_failure_row_with_nonempty_waypoints():
    row = schema.PredictionRow(
        scenario_id="scn-1",
        model_id="qwen_zs_bf16",
        model_config_hash="hash1",
        seed=0,
        waypoints=_make_waypoints(),
        inference_ms=1.0,
        failure_flag=True,  # contradicts non-empty waypoints
        raw_text="oops",
    )
    df = schema.rows_to_dataframe([row])
    issues = schema.validate_predictions(df)
    assert any(i.field == "waypoints_json" for i in issues)


def test_validate_predictions_catches_negative_inference_ms():
    row = _make_row()
    df = schema.rows_to_dataframe([row])
    df.loc[0, "inference_ms"] = -1.0
    issues = schema.validate_predictions(df)
    assert any(i.field == "inference_ms" for i in issues)


def test_validate_predictions_or_raise_raises_on_issues():
    row = _make_row()
    df = schema.rows_to_dataframe([row])
    df.loc[0, "inference_ms"] = -1.0
    with pytest.raises(schema.PredictionValidationError):
        schema.validate_predictions_or_raise(df)


def test_validate_predictions_missing_column_reported_once():
    df = schema.rows_to_dataframe([_make_row()]).drop(columns=["failure_flag"])
    issues = schema.validate_predictions(df)
    assert any(i.field == "failure_flag" for i in issues)


# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------


def test_future_offsets_contract():
    assert len(schema.FUTURE_OFFSETS) == 20
    assert schema.FUTURE_OFFSETS[0] == 0.25
    assert schema.FUTURE_OFFSETS[-1] == 5.0


def test_model_ids_contract_has_all_four_runs():
    assert schema.MODEL_IDS == (
        "kinematic",
        "qwen_zs_bf16",
        "qwen_zs_bf16_rep",
        "qwen_zs_int4",
    )
