"""Tests for src/e2egate/data/synthetic.py: the seeded synthetic scenario
generator that makes Phase 1a testable without any real Waymo data
(PLAN.md D7, Section 4)."""

from __future__ import annotations

from e2egate.data import cache, synthetic, taxonomy
from e2egate.data import index as index_mod


def test_counts_for_total_distributes_remainder_to_first_clusters():
    counts = synthetic.counts_for_total(25)  # 25 = 2*11 + 3
    assert sum(counts.values()) == 25
    for i, cluster in enumerate(taxonomy.CLUSTERS):
        assert counts[cluster] == (3 if i < 3 else 2)


def test_counts_for_total_zero_gives_all_zero():
    counts = synthetic.counts_for_total(0)
    assert set(counts.keys()) == taxonomy.CLUSTER_SET
    assert all(v == 0 for v in counts.values())


def test_generate_synthetic_cache_total_covers_all_11_clusters(tmp_path):
    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=33, seed=0)
    assert len(df) == 33
    assert set(df["cluster"]) == taxonomy.CLUSTER_SET
    assert (df["cache_version"] == synthetic.SYNTHETIC_CACHE_VERSION).all()


def test_generate_synthetic_cache_is_deterministic_given_same_seed(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    df_a = synthetic.generate_synthetic_cache_total(out_a, total_n=11, seed=7)
    df_b = synthetic.generate_synthetic_cache_total(out_b, total_n=11, seed=7)

    assert df_a.equals(df_b)
    # Also compare the underlying per-scenario ego history, not just the index.
    for scenario_id in df_a["scenario_id"]:
        rec_a = cache.read_scenario(out_a, scenario_id)
        rec_b = cache.read_scenario(out_b, scenario_id)
        assert rec_a.ego == rec_b.ego
        assert rec_a.gt_trajectory == rec_b.gt_trajectory


def test_generate_synthetic_cache_different_seeds_differ(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    df_a = synthetic.generate_synthetic_cache_total(out_a, total_n=11, seed=1)
    df_b = synthetic.generate_synthetic_cache_total(out_b, total_n=11, seed=2)

    assert not df_a["ego_speed_mps"].equals(df_b["ego_speed_mps"])


def test_generate_synthetic_cache_with_per_cluster_mapping(tmp_path):
    df = synthetic.generate_synthetic_cache(tmp_path, seed=0, counts={"Construction": 4}, default_count=1)
    counts = df["cluster"].value_counts().to_dict()
    assert counts["Construction"] == 4
    assert counts["Cyclists"] == 1  # falls back to default_count


def test_generate_synthetic_cache_rejects_non_canonical_cluster_key(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        synthetic.generate_synthetic_cache(tmp_path, counts={"not-a-cluster": 1})


def test_generate_synthetic_cache_produces_frames_for_default_cameras(tmp_path):
    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=1, seed=0)
    scenario_id = df["scenario_id"].iloc[0]
    record = cache.read_scenario(tmp_path, scenario_id)
    assert {f.camera for f in record.frames} == set(synthetic.DEFAULT_CAMERAS)


def test_synthetic_cache_passes_index_validation(tmp_path):
    synthetic.generate_synthetic_cache_total(tmp_path, total_n=22, seed=3)
    issues = index_mod.validate_index(tmp_path)
    assert issues == []


def test_synthetic_ego_history_includes_stationary_scenarios(tmp_path):
    # _STATIONARY_PROB > 0, so a reasonably large synthetic batch should
    # include at least one scenario with speed 0 at t=0. This is the
    # exact condition that makes R11 (heading degeneracy) reachable.
    df = synthetic.generate_synthetic_cache_total(tmp_path, total_n=110, seed=0)
    assert (df["ego_speed_mps"] == 0.0).any()
