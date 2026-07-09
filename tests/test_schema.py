"""Tests for src/e2egate/data/cache.py (eval-cache layout contract) and
src/e2egate/data/index.py (index.parquet build/validate). PLAN.md Section 3.
"""

from __future__ import annotations

import pytest

from e2egate.data import cache, index as index_mod


# ---------------------------------------------------------------------------
# frame_filename / parse_frame_filename
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "camera",
    ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"],
)
def test_frame_filename_round_trip_for_real_waymo_camera_names(camera):
    # Regression test: real Waymo camera names contain underscores
    # (dataset_pb2.CameraName.Name values); frame_filename must accept
    # them, not just alphanumeric names.
    filename = cache.frame_filename(camera, 0.0)
    parsed_camera, parsed_offset = cache.parse_frame_filename(filename)
    assert parsed_camera == camera
    assert parsed_offset == 0.0


def test_frame_filename_round_trip_negative_offset():
    filename = cache.frame_filename("FRONT_LEFT", -3.75)
    parsed_camera, parsed_offset = cache.parse_frame_filename(filename)
    assert parsed_camera == "FRONT_LEFT"
    assert parsed_offset == -3.75


@pytest.mark.parametrize("bad_camera", ["FRONT-LEFT", "FRONT LEFT", "FRONT.LEFT", ""])
def test_frame_filename_rejects_non_alphanumeric_underscore_camera(bad_camera):
    with pytest.raises(ValueError):
        cache.frame_filename(bad_camera, 0.0)


def test_parse_frame_filename_rejects_malformed_name():
    with pytest.raises(ValueError):
        cache.parse_frame_filename("not_a_valid_frame_name.jpg")


# ---------------------------------------------------------------------------
# fixtures: a small hand-built ScenarioRecord
# ---------------------------------------------------------------------------


def _make_record(scenario_id: str = "scn-0001", cluster: str = "Construction"):
    ego = cache.EgoHistory(
        routing_command="GO_STRAIGHT",
        steps=(
            cache.EgoStep(t_offset_s=-0.25, x=-1.0, y=0.0, heading_rad=0.0, speed_mps=4.0),
            cache.EgoStep(t_offset_s=0.0, x=0.0, y=0.0, heading_rad=0.0, speed_mps=4.0),
        ),
    )
    gt = cache.GroundTruthTrajectory(
        waypoints=(cache.Waypoint(t_offset_s=0.25, x=1.0, y=0.0, z=0.0),)
    )
    raters = (
        cache.RaterTrajectory(
            score=8.0, waypoints=(cache.Waypoint(t_offset_s=0.25, x=1.1, y=0.0, z=0.0),)
        ),
    )
    frames = (
        cache.FrameRef(camera="FRONT_LEFT", offset_s=0.0, data=b"\x00\x01\x02"),
        cache.FrameRef(camera="FRONT", offset_s=0.0, data=b"\x03\x04\x05"),
    )
    return cache.ScenarioRecord(
        scenario_id=scenario_id,
        cluster=cluster,
        source_shard="shard-000.tfrecord",
        cache_version="test-v1",
        ego=ego,
        gt_trajectory=gt,
        rater_trajectories=raters,
        frames=frames,
    )


# ---------------------------------------------------------------------------
# write_scenario / read_scenario round trip
# ---------------------------------------------------------------------------


def test_write_read_scenario_round_trip(tmp_path):
    record = _make_record()
    cache.write_scenario(tmp_path, record)

    read_back = cache.read_scenario(tmp_path, record.scenario_id)

    assert read_back.scenario_id == record.scenario_id
    assert read_back.cluster == record.cluster
    assert read_back.source_shard == record.source_shard
    assert read_back.cache_version == record.cache_version
    assert read_back.ego == record.ego
    assert read_back.gt_trajectory == record.gt_trajectory
    assert read_back.rater_trajectories == record.rater_trajectories
    # frames come back sorted by filename, not necessarily insertion order
    assert {f.camera for f in read_back.frames} == {f.camera for f in record.frames}
    for f in read_back.frames:
        orig = next(o for o in record.frames if o.camera == f.camera)
        assert f.data == orig.data


def test_read_scenario_missing_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        cache.read_scenario(tmp_path, "does-not-exist")


def test_scenario_record_has_rater_labels_and_count():
    record = _make_record()
    assert record.has_rater_labels is True
    assert record.n_rater_trajs == 1

    no_raters = cache.ScenarioRecord(
        scenario_id="scn-0002",
        cluster=record.cluster,
        source_shard=record.source_shard,
        cache_version=record.cache_version,
        ego=record.ego,
        gt_trajectory=record.gt_trajectory,
        rater_trajectories=(),
        frames=record.frames,
    )
    assert no_raters.has_rater_labels is False
    assert no_raters.n_rater_trajs == 0


def test_ego_history_speed_at_t0_is_last_step():
    record = _make_record()
    assert record.ego.speed_at_t0_mps == 4.0


def test_ego_history_speed_at_t0_raises_on_empty_steps():
    ego = cache.EgoHistory(routing_command="GO_STRAIGHT", steps=())
    with pytest.raises(ValueError):
        ego.speed_at_t0_mps


def test_list_scenario_ids_empty_cache_returns_empty_list(tmp_path):
    assert cache.list_scenario_ids(tmp_path) == []


# ---------------------------------------------------------------------------
# index.py: build_index / validate_index
# ---------------------------------------------------------------------------


def test_build_index_from_written_scenarios(tmp_path):
    for i in range(3):
        cache.write_scenario(tmp_path, _make_record(scenario_id=f"scn-{i:04d}"))

    df = index_mod.build_index(tmp_path)

    assert list(df.columns) == list(cache.INDEX_COLUMNS)
    assert len(df) == 3
    assert set(df["scenario_id"]) == {"scn-0000", "scn-0001", "scn-0002"}
    assert (df["cluster"] == "Construction").all()
    assert (df["ego_speed_mps"] == 4.0).all()
    assert (df["n_rater_trajs"] == 1).all()
    assert bool(df["has_rater_labels"].all())


def test_build_index_empty_cache_is_not_an_error(tmp_path):
    df = index_mod.build_index(tmp_path)
    assert len(df) == 0
    assert list(df.columns) == list(cache.INDEX_COLUMNS)


def test_validate_index_clean_cache_has_no_issues(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    cache.write_index(tmp_path, df)

    issues = index_mod.validate_index(tmp_path)
    assert issues == []


def test_validate_index_catches_missing_column(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path).drop(columns=["ego_speed_mps"])

    issues = index_mod.validate_index(tmp_path, df)
    assert any(i.field == "ego_speed_mps" for i in issues)


def test_validate_index_catches_bad_cluster_name(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    df.loc[0, "cluster"] = "not-a-real-cluster"

    issues = index_mod.validate_index(tmp_path, df)
    assert any(i.field == "cluster" for i in issues)


def test_validate_index_catches_negative_speed(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    df.loc[0, "ego_speed_mps"] = -1.0

    issues = index_mod.validate_index(tmp_path, df)
    assert any(i.field == "ego_speed_mps" for i in issues)


def test_validate_index_catches_inconsistent_rater_flag(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    df.loc[0, "has_rater_labels"] = False  # n_rater_trajs is still 1

    issues = index_mod.validate_index(tmp_path, df)
    assert any(i.field == "has_rater_labels" for i in issues)


def test_validate_index_catches_missing_scenario_dir(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    df.loc[0, "scenario_id"] = "scenario-that-was-never-written"

    issues = index_mod.validate_index(tmp_path, df)
    assert any(i.field == "scenario_dir" for i in issues)


def test_validate_index_or_raise_raises_on_issues(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    df.loc[0, "ego_speed_mps"] = -1.0

    with pytest.raises(index_mod.CacheValidationError):
        index_mod.validate_index_or_raise(tmp_path, df)


def test_write_index_then_read_index_round_trip(tmp_path):
    cache.write_scenario(tmp_path, _make_record())
    df = index_mod.build_index(tmp_path)
    cache.write_index(tmp_path, df)

    read_back = cache.read_index(tmp_path)
    assert list(read_back.columns[: len(cache.INDEX_COLUMNS)]) == list(cache.INDEX_COLUMNS)
    assert len(read_back) == 1


def test_read_index_missing_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        cache.read_index(tmp_path)
