"""Bucket grouping for the gate (PLAN.md Section 6.2): the decision
family is fixed at m=12 groups always -- "Overall" plus all 11 canonical
`taxonomy.CLUSTERS` -- regardless of which groups happen to clear
`n_min` in a given run. This module only defines group membership; the
n_min/NO-TEST decision itself belongs to `e2egate.gate.decisions`.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from e2egate.data import taxonomy

OVERALL = "Overall"

# Fixed decision family, in presentation order: Overall first, then the
# 11 canonical clusters in taxonomy.CLUSTERS' own order.
GROUPS: tuple[str, ...] = (OVERALL,) + taxonomy.CLUSTERS


def group_scenario_ids(
    scenario_clusters: Mapping[str, str]
) -> dict[str, list[str]]:
    """`scenario_clusters`: scenario_id -> canonical cluster name (e.g.
    from index.parquet or a scored-results frame). Returns all 12 fixed
    groups, in GROUPS order; "Overall" holds every scenario_id, each
    cluster group holds just its own. Raises ValueError (naming the bad
    value) if any cluster is not canonical."""
    bad = [c for c in scenario_clusters.values() if not taxonomy.is_canonical(c)]
    if bad:
        raise ValueError(
            f"non-canonical cluster value(s) found: {sorted(set(bad))!r}; "
            f"expected one of {list(taxonomy.CLUSTERS)!r}"
        )

    groups: dict[str, list[str]] = {OVERALL: list(scenario_clusters.keys())}
    for cluster in taxonomy.CLUSTERS:
        groups[cluster] = [
            sid for sid, c in scenario_clusters.items() if c == cluster
        ]
    return groups


def group_sizes(scenario_clusters: Mapping[str, str]) -> dict[str, int]:
    return {group: len(ids) for group, ids in group_scenario_ids(scenario_clusters).items()}
