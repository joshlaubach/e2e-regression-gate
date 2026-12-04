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


# Golden values: produced by executing the ORIGINAL notebook cells 1-4 (before the port)
# on the synthetic fallback with SMALL_COUNTS (40 scenarios) and seed 2026.
GOLDEN_FAILED_IDS = {
    "champion": [
        "synthetic-cut-ins-0003",
        "synthetic-cyclists-0002",
        "synthetic-multi-lane-maneuvers-0001",
        "synthetic-multi-lane-maneuvers-0003",
        "synthetic-single-lane-maneuvers-0002",
        "synthetic-special-vehicles-0002",
    ],
    "candidate": [
        "synthetic-construction-0000",
        "synthetic-construction-0001",
        "synthetic-cut-ins-0001",
        "synthetic-foreign-object-debris-0000",
        "synthetic-multi-lane-maneuvers-0001",
        "synthetic-multi-lane-maneuvers-0002",
        "synthetic-others-0001",
        "synthetic-others-0003",
        "synthetic-single-lane-maneuvers-0001",
        "synthetic-single-lane-maneuvers-0002",
        "synthetic-special-vehicles-0000",
        "synthetic-special-vehicles-0002",
    ],
}
GOLDEN_MEAN_RFS = {
    "kinematic": 7.525207,
    "champion": 5.964127,
    "replicate": 5.964127,
    "candidate": 5.25362,
}


def _failed_ids(frame):
    return sorted(frame.loc[frame["failure_flag"], "scenario_id"])


def test_failure_rows_match_the_notebook_for_each_model(synthetic_scored):
    assert _failed_ids(synthetic_scored["kinematic"]) == []
    assert _failed_ids(synthetic_scored["champion"]) == GOLDEN_FAILED_IDS["champion"]
    assert _failed_ids(synthetic_scored["replicate"]) == GOLDEN_FAILED_IDS["champion"]
    assert _failed_ids(synthetic_scored["candidate"]) == GOLDEN_FAILED_IDS["candidate"]


def test_mean_rfs_per_role_matches_the_notebook(synthetic_scored):
    means = {role: round(float(frame["rfs"].mean()), 6) for role, frame in synthetic_scored.items()}
    assert means == pytest.approx(GOLDEN_MEAN_RFS, abs=1e-6)


def test_candidate_is_worse_than_champion_on_foreign_object_debris(synthetic_scored):
    def fod_mean(role):
        frame = synthetic_scored[role]
        return float(frame.loc[frame["cluster"] == "Foreign Object Debris", "rfs"].mean())

    assert fod_mean("candidate") == pytest.approx(4.0)
    assert fod_mean("champion") == pytest.approx(8.875)
    assert fod_mean("candidate") < fod_mean("champion")


def test_prediction_rows_carry_the_notebook_model_ids_seeds_and_failure_text(synthetic_session, synthetic_scored):
    pred_dir = synthetic_session.scratch / "predictions"
    expected = {"demo_champion": 1, "demo_champion_rep": 2, "demo_candidate": 3}
    for model_id, seed in expected.items():
        preds = schema.read_predictions(pred_dir / f"{model_id}.parquet")
        assert set(preds["model_id"]) == {model_id}
        assert set(preds["seed"]) == {seed}
        failures = preds[preds["failure_flag"]]
        assert len(failures) > 0
        assert set(failures["raw_text"]) == {"<no usable answer>"}


def test_load_scored_rejects_duplicate_scenario_ids(small_results_cfg, tmp_path, monkeypatch):
    root = tmp_path / "cache"
    synthetic.generate_synthetic_cache(root, seed=1, counts=SMALL_COUNTS)
    _write_predictions(tmp_path, "kinematic", root)
    session = loading.open_session(small_results_cfg, tmp_path, environ={"E2E_CACHE_ROOT": str(root)})
    good = loading.load_scored(small_results_cfg, session)["kinematic"]
    duplicated = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    scores_dir = tmp_path / "data" / "scores"
    scores_dir.mkdir(parents=True)
    (scores_dir / "kinematic.parquet").write_bytes(b"")  # makes the scores path "exist"
    monkeypatch.setattr(scoring, "read_scored", lambda path: duplicated)
    with pytest.raises(ValueError, match="duplicate scenario ids in kinematic"):
        loading.load_scored(small_results_cfg, session)


def test_empty_yaml_is_an_error(tmp_path):
    path = tmp_path / "results.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_results_config(path)


def test_non_mapping_yaml_is_an_error(tmp_path):
    path = tmp_path / "results.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_results_config(path)


def test_unknown_top_level_section_is_an_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw.update(extra_section={}))
    with pytest.raises(ValueError, match="extra_section"):
        load_results_config(path)


def test_missing_synthetic_model_key_is_a_type_error_not_a_key_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["synthetic_models"]["champion"].pop("worse_clusters"))
    with pytest.raises(TypeError, match="worse_clusters"):
        load_results_config(path)


def test_missing_palette_key_is_a_type_error_not_a_key_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["palette"].pop("seq_blue"))
    with pytest.raises(TypeError, match="seq_blue"):
        load_results_config(path)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_fail_rate_outside_unit_interval_is_an_error(tmp_path, bad):
    path = _config_with(tmp_path, lambda raw: raw["synthetic_models"]["candidate"].update(fail_rate=bad))
    with pytest.raises(ValueError, match="fail_rate"):
        load_results_config(path)


def test_negative_wobble_is_an_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["synthetic_models"]["champion"].update(wobble_m=-1.0))
    with pytest.raises(ValueError, match="wobble"):
        load_results_config(path)


def test_non_positive_dpi_is_an_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["plots"].update(save_dpi=0))
    with pytest.raises(ValueError, match="dpi"):
        load_results_config(path)


def test_empty_roles_is_an_error(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw.update(roles={}))
    with pytest.raises(ValueError, match="roles"):
        load_results_config(path)


def test_synthetic_models_must_cover_champion_and_candidate(tmp_path):
    path = _config_with(tmp_path, lambda raw: raw["synthetic_models"].pop("candidate"))
    with pytest.raises(ValueError, match="candidate"):
        load_results_config(path)


@pytest.mark.parametrize("bad", ["Foreign Object Debris", ["Foreign Objects"]])
def test_worse_clusters_must_be_a_list_of_known_buckets(tmp_path, bad):
    def mutate(raw):
        raw["synthetic_models"]["candidate"]["worse_clusters"] = bad

    with pytest.raises(ValueError, match="worse_clusters"):
        load_results_config(_config_with(tmp_path, mutate))
