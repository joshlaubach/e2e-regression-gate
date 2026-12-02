"""Results config and loading (src/e2egate/results/config.py, loading.py)."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest
import yaml

from conftest import REPO_ROOT, SMALL_COUNTS
from e2egate.data import cache, synthetic
from e2egate.eval import scoring
from e2egate.models import kinematic, schema
from e2egate.results import loading
from e2egate.results.config import load_results_config

FORCE = {"E2E_EDA_FORCE_SYNTHETIC": "1"}


@pytest.fixture(scope="module")
def results_cfg():
    return load_results_config(REPO_ROOT / "configs" / "results.yaml")


@pytest.fixture(scope="module")
def small_results_cfg(results_cfg):
    return dataclasses.replace(results_cfg, synthetic_counts=SMALL_COUNTS)


@pytest.fixture(scope="module")
def synthetic_session(small_results_cfg):
    return loading.open_session(small_results_cfg, REPO_ROOT, environ=FORCE)


@pytest.fixture(scope="module")
def synthetic_scored(small_results_cfg, synthetic_session):
    return loading.load_scored(small_results_cfg, synthetic_session)


def _config_with(tmp_path, mutate):
    raw = yaml.safe_load((REPO_ROOT / "configs" / "results.yaml").read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "results.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_config_values_match_the_notebook_constants(results_cfg):
    assert results_cfg.seed == 2026
    assert sum(results_cfg.synthetic_counts.values()) == 479
    assert list(results_cfg.roles) == ["kinematic", "champion", "replicate", "candidate"]
    assert results_cfg.model_ids(real=True)["candidate"] == "qwen_zs_int4"
    assert results_cfg.model_ids(real=False)["replicate"] == "demo_champion_rep"
    assert results_cfg.synthetic_models["candidate"].worse_clusters == ("Foreign Object Debris",)
    assert results_cfg.palette.seq_blue[0] == "#cce3fd"


def test_missing_section_is_an_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw.pop("roles"))
    with pytest.raises(ValueError, match="roles"):
        load_results_config(path)


def test_unknown_key_is_an_error_not_silently_ignored(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["plots"].update(save_dpii=1))
    with pytest.raises(TypeError):
        load_results_config(path)


def test_forced_synthetic_session_uses_a_scratch_cache(synthetic_session):
    assert synthetic_session.real is False
    assert len(synthetic_session.index) == 40
    assert cache.index_path(synthetic_session.cache_root).is_file()


def test_same_seed_builds_the_same_synthetic_index(small_results_cfg, synthetic_session):
    again = loading.open_session(small_results_cfg, REPO_ROOT, environ=FORCE)
    pd.testing.assert_frame_equal(again.index, synthetic_session.index)


def test_cache_root_override_selects_the_real_path(small_results_cfg, tmp_path):
    root = tmp_path / "cache"
    synthetic.generate_synthetic_cache(root, seed=1, counts=SMALL_COUNTS)
    session = loading.open_session(small_results_cfg, REPO_ROOT, environ={"E2E_CACHE_ROOT": str(root)})
    assert session.real is True
    assert session.cache_root == root
    assert len(session.index) == 40


def test_force_synthetic_wins_over_an_existing_cache(small_results_cfg, tmp_path):
    root = tmp_path / "cache"
    synthetic.generate_synthetic_cache(root, seed=1, counts=SMALL_COUNTS)
    session = loading.open_session(small_results_cfg, REPO_ROOT, environ={"E2E_CACHE_ROOT": str(root), **FORCE})
    assert session.real is False
    assert session.cache_root != root


def test_missing_cache_falls_back_to_synthetic(small_results_cfg, tmp_path):
    session = loading.open_session(small_results_cfg, REPO_ROOT, environ={"E2E_CACHE_ROOT": str(tmp_path / "none")})
    assert session.real is False


def test_synthetic_scored_has_all_roles_in_order_with_unique_ids(synthetic_scored, synthetic_session):
    assert list(synthetic_scored) == ["kinematic", "champion", "replicate", "candidate"]
    ids = set(synthetic_session.index["scenario_id"])
    for role, frame in synthetic_scored.items():
        assert frame["scenario_id"].is_unique, role
        assert set(frame["scenario_id"]) == ids, role
        assert "rfs" in frame.columns


def test_replicate_matches_the_champion_scores(synthetic_scored):
    pd.testing.assert_series_equal(
        synthetic_scored["champion"]["rfs"], synthetic_scored["replicate"]["rfs"], check_names=False
    )


def test_synthetic_scoring_is_deterministic_for_a_seed(small_results_cfg, synthetic_scored):
    session = loading.open_session(small_results_cfg, REPO_ROOT, environ=FORCE)
    again = loading.load_scored(small_results_cfg, session)
    for role in synthetic_scored:
        pd.testing.assert_frame_equal(again[role], synthetic_scored[role])


def test_noisy_rows_fail_rate_one_gives_only_failures(small_results_cfg, synthetic_session):
    records = [cache.read_scenario(synthetic_session.cache_root, s) for s in synthetic_session.index["scenario_id"]]
    rows = loading.noisy_rows(records, "m", seed=5, wobble=1.0, fail_rate=1.0, inference_ms=1.0, failure_text="x")
    assert len(rows) == len(records)
    assert all(r.failure_flag for r in rows)


def test_noisy_rows_are_reproducible_and_wobble_the_future(synthetic_session):
    records = [cache.read_scenario(synthetic_session.cache_root, s) for s in synthetic_session.index["scenario_id"]]
    kwargs = dict(seed=5, wobble=1.0, fail_rate=0.0, inference_ms=1.0, failure_text="x")
    first = loading.noisy_rows(records, "m", **kwargs)
    second = loading.noisy_rows(records, "m", **kwargs)
    assert first == second
    assert first[0].waypoints[0].x != records[0].gt_trajectory.waypoints[0].x


def _write_predictions(repo_root, model_id, cache_root):
    records = [cache.read_scenario(cache_root, s) for s in cache.read_index(cache_root)["scenario_id"]]
    path = schema.predictions_path(repo_root / "data" / "predictions", model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema.write_predictions(path, kinematic.predict_all(records))
    return path


def test_real_mode_scores_available_predictions_and_skips_missing_roles(small_results_cfg, tmp_path):
    root = tmp_path / "cache"
    synthetic.generate_synthetic_cache(root, seed=1, counts=SMALL_COUNTS)
    _write_predictions(tmp_path, "kinematic", root)
    session = loading.open_session(small_results_cfg, tmp_path, environ={"E2E_CACHE_ROOT": str(root)})
    scored = loading.load_scored(small_results_cfg, session)
    assert list(scored) == ["kinematic"]
    assert len(scored["kinematic"]) == 40


def test_real_mode_prefers_a_scores_file_over_predictions(small_results_cfg, tmp_path):
    root = tmp_path / "cache"
    synthetic.generate_synthetic_cache(root, seed=1, counts=SMALL_COUNTS)
    pred_path = _write_predictions(tmp_path, "kinematic", root)
    rows = scoring.score_predictions(root, pred_path)
    scores_path = scoring.scored_path(tmp_path / "data" / "scores", "kinematic")
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scoring.write_scored(scores_path, rows[:7])  # distinguishable from a re-score of 40
    session = loading.open_session(small_results_cfg, tmp_path, environ={"E2E_CACHE_ROOT": str(root)})
    scored = loading.load_scored(small_results_cfg, session)
    assert len(scored["kinematic"]) == 7
