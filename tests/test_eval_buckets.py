"""Tests for src/e2egate/eval/buckets.py: the fixed 12-group decision
family (PLAN.md Section 6.2). Not e2egate.data.taxonomy's bucket_counts
(see tests/test_buckets.py for that)."""

from __future__ import annotations

import pytest

from e2egate.data import taxonomy
from e2egate.eval import buckets


def test_groups_is_overall_plus_all_11_canonical_clusters():
    assert buckets.GROUPS[0] == buckets.OVERALL
    assert buckets.GROUPS[1:] == taxonomy.CLUSTERS
    assert len(buckets.GROUPS) == 12


def test_group_scenario_ids_overall_holds_everything():
    scenario_clusters = {"a": "Construction", "b": "Pedestrians", "c": "Construction"}
    groups = buckets.group_scenario_ids(scenario_clusters)
    assert set(groups[buckets.OVERALL]) == {"a", "b", "c"}


def test_group_scenario_ids_splits_by_cluster():
    scenario_clusters = {"a": "Construction", "b": "Pedestrians", "c": "Construction"}
    groups = buckets.group_scenario_ids(scenario_clusters)
    assert set(groups["Construction"]) == {"a", "c"}
    assert set(groups["Pedestrians"]) == {"b"}


def test_group_scenario_ids_includes_all_12_groups_even_if_empty():
    scenario_clusters = {"a": "Construction"}
    groups = buckets.group_scenario_ids(scenario_clusters)
    assert set(groups.keys()) == set(buckets.GROUPS)
    assert groups["Spotlight"] == []  # PLAN.md D10: real val split has zero Spotlight


def test_group_scenario_ids_rejects_non_canonical_cluster():
    with pytest.raises(ValueError):
        buckets.group_scenario_ids({"a": "not-a-real-cluster"})


def test_group_sizes_matches_group_scenario_ids_lengths():
    scenario_clusters = {"a": "Construction", "b": "Pedestrians", "c": "Construction"}
    sizes = buckets.group_sizes(scenario_clusters)
    assert sizes[buckets.OVERALL] == 3
    assert sizes["Construction"] == 2
    assert sizes["Pedestrians"] == 1
    assert sizes["Cyclists"] == 0
