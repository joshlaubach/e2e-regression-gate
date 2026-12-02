"""Audit config and cache loading (src/e2egate/audit/config.py, loading.py)."""

from __future__ import annotations

import random

import numpy as np
import pytest
import yaml
from PIL import Image

from conftest import EGO_STEPS, FUTURE_STEPS, REPO_ROOT
from e2egate.audit import loading
from e2egate.audit.config import load_audit_config
from e2egate.data import cache


def test_config_values_match_the_documented_thresholds(audit_cfg):
    assert audit_cfg.seed == 2026
    assert len(audit_cfg.cameras) == 8
    assert audit_cfg.tags.dark_brightness == 60.0
    assert audit_cfg.tags.glare_fraction == 0.5
    assert audit_cfg.integrity.expected_dt_s == 0.25
    assert audit_cfg.resampling.ci_percentiles == (2.5, 97.5)
    assert sum(audit_cfg.synthetic_counts.values()) == 479  # the real bucket sizes


def _config_with(tmp_path, mutate):
    raw = yaml.safe_load((REPO_ROOT / "configs" / "audit.yaml").read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_missing_section_is_an_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw.pop("tags"))
    with pytest.raises(ValueError, match="tags"):
        load_audit_config(path)


def test_unknown_key_is_an_error_not_silently_ignored(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["tags"].update(dark_brightnes=1))
    with pytest.raises(TypeError):
        load_audit_config(path)


def test_forced_synthetic_session_has_decodable_frames_and_no_raw_dir(audit_session):
    assert audit_session.real is False
    assert audit_session.raw_dir is None
    assert len(audit_session.index) == 40
    first = audit_session.index["scenario_id"].iloc[0]
    frames = list(cache.frames_dir(audit_session.cache_root, first).glob("*.jpg"))
    assert len(frames) == 8
    with Image.open(frames[0]) as frame:
        frame.load()  # raises if the bytes are not a real JPEG


def test_cache_dir_override_opens_the_real_path(audit_session, small_cfg):
    session = loading.open_session(small_cfg, REPO_ROOT, environ={"E2E_CACHE_DIR": str(audit_session.cache_root)})
    assert session.real is True
    assert session.cache_root == audit_session.cache_root
    assert session.raw_dir == REPO_ROOT / small_cfg.paths.raw_dir
    assert len(session.index) == len(audit_session.index)


def test_same_seed_builds_the_same_synthetic_cache(small_cfg, audit_session):
    again = loading.open_session(small_cfg, REPO_ROOT, environ={"E2E_EDA_FORCE_SYNTHETIC": "1"})
    assert again.index["ego_speed_mps"].tolist() == audit_session.index["ego_speed_mps"].tolist()


def test_arrays_have_the_documented_shapes_and_order(audit_arrays, audit_session):
    n = len(audit_session.index)
    assert audit_arrays.ids == list(audit_session.index["scenario_id"])
    assert audit_arrays.ego.shape == (n, EGO_STEPS, 5)
    assert audit_arrays.gt.shape == (n, FUTURE_STEPS, 3)
    assert audit_arrays.rat.shape[:2] == (n, 3) and audit_arrays.rat.shape[3] == 2
    assert audit_arrays.n_future_steps == FUTURE_STEPS
    assert (audit_arrays.n_rater == 3).all()
    assert (audit_arrays.ego[:, -1, 0] == 0).all()  # history ends at t = 0


def test_variable_length_rater_paths_are_nan_padded_with_their_length_kept(audit_session, tmp_path):
    index = audit_session.index.iloc[:2]
    root = tmp_path / "cache"
    for sid in index["scenario_id"]:
        record = cache.read_scenario(audit_session.cache_root, sid)
        short = record.rater_trajectories[0].waypoints[:5]
        record = type(record)(
            **{
                **record.__dict__,
                "rater_trajectories": (type(record.rater_trajectories[0])(score=1.0, waypoints=short),)
                + record.rater_trajectories[1:],
            }
        )
        cache.write_scenario(root, record)
    arrays = loading.load_arrays(root, index)
    assert arrays.rat_len[:, 0].tolist() == [5, 5]
    assert np.isnan(arrays.rat[:, 0, 5:, :]).all()
    assert not np.isnan(arrays.rat[:, 1, :FUTURE_STEPS, :]).any()


def test_scenario_meta_derives_the_recording_sequence(audit_session, audit_arrays):
    synthetic = loading.scenario_meta(audit_session.index, audit_arrays, real=False)
    assert synthetic["sequence"].tolist() == audit_arrays.ids  # synthetic ids are their own sequence
    real = loading.scenario_meta(audit_session.index, audit_arrays, real=True)
    assert real["sequence"].iloc[0] == audit_arrays.ids[0].rsplit("-", 1)[0]
    assert real["routing"].tolist() == audit_arrays.routing


def test_inventory_counts_every_file(audit_session):
    inv = loading.inventory(audit_session.cache_root)
    assert inv.table.loc[".jpg", "files"] == 40 * 8
    assert inv.n_files == int(inv.table["files"].sum())
    assert inv.total_mb > 0


def test_camera_names_and_frame_counts(audit_session, small_cfg):
    assert loading.camera_names(audit_session.cache_root) == sorted(small_cfg.cameras)
    counts = loading.frames_per_scenario(audit_session.cache_root, list(audit_session.index["scenario_id"]))
    assert (counts == 8).all()


def test_seed_everything_pins_global_generators():
    loading.seed_everything(7)
    first = (random.random(), np.random.random())  # noqa: NPY002
    loading.seed_everything(7)
    assert (random.random(), np.random.random()) == first  # noqa: NPY002


def test_full_read_timing_is_positive(audit_session):
    ids = list(audit_session.index["scenario_id"])
    assert loading.full_read_milliseconds(audit_session.cache_root, ids, 3) > 0


def test_synthetic_frames_are_written_in_sorted_file_order(small_cfg, tmp_path, monkeypatch):
    first = loading._build_synthetic_cache(tmp_path / "a", small_cfg)
    original = type(tmp_path).iterdir

    def reversed_iterdir(self):  # a file system may list in any order
        return iter(sorted(original(self), reverse=True))

    monkeypatch.setattr(type(tmp_path), "iterdir", reversed_iterdir)
    second = loading._build_synthetic_cache(tmp_path / "b", small_cfg)
    sid = first["scenario_id"].iloc[0]
    for name in sorted(p.name for p in cache.frames_dir(tmp_path / "a", sid).glob("*.jpg")):
        assert (cache.frames_dir(tmp_path / "a", sid) / name).read_bytes() == (
            cache.frames_dir(tmp_path / "b", sid) / name
        ).read_bytes()
    assert first.equals(second)


def test_loading_an_empty_index_is_a_clear_error(audit_session):
    with pytest.raises(ValueError, match="no scenarios"):
        loading.load_arrays(audit_session.cache_root, audit_session.index.iloc[:0])


def test_loading_a_cache_with_no_rater_trajectories_is_a_clear_error(audit_session, tmp_path):
    record = cache.read_scenario(audit_session.cache_root, audit_session.index["scenario_id"].iloc[0])
    cache.write_scenario(tmp_path, type(record)(**{**record.__dict__, "rater_trajectories": ()}))
    with pytest.raises(ValueError, match="rater"):
        loading.load_arrays(tmp_path, audit_session.index.iloc[:1])


def test_full_read_timing_divides_by_the_scenarios_actually_read(audit_session, monkeypatch):
    ids = list(audit_session.index["scenario_id"])[:2]
    ticks = iter([0.0, 1.0])
    monkeypatch.setattr(loading.time, "perf_counter", lambda: next(ticks))
    assert loading.full_read_milliseconds(audit_session.cache_root, ids, 5) == pytest.approx(500.0)


def test_full_read_timing_with_nothing_to_read_is_a_clear_error(audit_session):
    with pytest.raises(ValueError, match="no scenarios"):
        loading.full_read_milliseconds(audit_session.cache_root, [], 3)
