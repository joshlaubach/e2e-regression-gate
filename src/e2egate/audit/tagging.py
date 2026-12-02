"""Scenario tags, class balance and the cross-tab tables built from them.

Tables are returned unsuppressed; e2egate.data.disclosure decides what may be shown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from e2egate.audit.config import TagsConfig
from e2egate.audit.kinematics import Motion
from e2egate.data import disclosure, taxonomy


def bucket_counts(index: pd.DataFrame) -> pd.Series:
    """Scenarios per scenario type, in the canonical type order (0 for absent types)."""
    return index["cluster"].value_counts().reindex(list(taxonomy.CLUSTERS), fill_value=0)


def bucket_tables(counts: pd.Series, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw, shown) table of scenarios per type with percentage share.

    The shown table carries a Total row, so suppression also stops a hidden count from
    being recovered by subtracting the shown ones from the total. The shown share reads
    ``<5 scenarios`` (or ``withheld``) wherever the count itself is hidden.
    """
    raw = counts.rename("scenarios").to_frame()
    raw["share_pct"] = (100 * raw["scenarios"] / n).round(1)
    with_total = raw[["scenarios"]].copy()
    with_total.loc["Total"] = with_total["scenarios"].sum()
    shown = disclosure.suppress_counts(with_total)
    shares = (100 * with_total["scenarios"] / n).round(1)
    hidden_text = {disclosure.HIDDEN: "<5 scenarios", disclosure.WITHHELD: disclosure.WITHHELD}
    shown["share_pct"] = [
        hidden_text.get(v, f"{p:.1f}") if isinstance(v, str) else f"{p:.1f}"
        for v, p in zip(shown["scenarios"], shares, strict=True)
    ]
    return raw, shown


def scenario_tags(
    front: pd.DataFrame,
    motion: Motion,
    maneuvers: np.ndarray,
    index: pd.DataFrame,
    cfg: TagsConfig,
) -> pd.DataFrame:
    """Boolean proxy tags per scenario, plus its ``cluster``.

    Args:
        front: front-camera rows of the image table, indexed by scenario position.
        motion: derived motion.
        maneuvers: observed manoeuvre label per scenario.
        index: the scenario index (provides the row labels and the cluster).
        cfg: thresholds (brightness is a 0-255 mean grey level).
    """
    if len(front) != len(index):
        raise ValueError("a front-camera image is missing or unreadable for some scenario")
    speed0 = motion.speed0_mps
    tags = pd.DataFrame(
        {
            "dark_scene": front["bright"] < cfg.dark_brightness,
            "glare_scene": front["glare"] > cfg.glare_fraction,
            "low_detail_front": front["detail"] < cfg.low_detail,
            "stationary": pd.Series(speed0 < cfg.stationary_speed_mps),
            "turning": pd.Series(np.isin(maneuvers, ["turns left", "turns right"])),
            "fast_over_15mps": pd.Series(speed0 > cfg.fast_speed_mps),
            "hard_braking": pd.Series(np.nanmin(motion.a_future, axis=1) < cfg.hard_braking_mps2),
        }
    )
    tags = tags.fillna(False).astype(bool)
    tags.index = index.index
    tags["cluster"] = index["cluster"].values
    return tags


def tag_prevalence(tags: pd.DataFrame) -> pd.DataFrame:
    """Scenarios carrying each tag."""
    return pd.DataFrame({"scenarios": tags.drop(columns="cluster").sum()})


def cooccurrence(tags: pd.DataFrame) -> pd.DataFrame:
    """How often each pair of tags occurs together (diagonal = tag total)."""
    t = tags.drop(columns="cluster").astype(int)
    return pd.DataFrame(t.T.to_numpy() @ t.to_numpy(), index=t.columns, columns=t.columns)


def cluster_by_routing(index: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Scenario type by routing command, with totals."""
    table = pd.crosstab(index["cluster"].values, meta["routing"].values)
    table.index.name = "cluster"
    table.columns.name = None
    return disclosure.with_totals(table)


def maneuver_by_routing(meta: pd.DataFrame) -> pd.DataFrame:
    """Observed manoeuvre by routing command, with totals."""
    return disclosure.with_totals(pd.crosstab(meta["maneuver"], meta["routing"]))


def cluster_by_dark(tags: pd.DataFrame) -> pd.DataFrame:
    """Scenario type by the dark-scene proxy, with totals."""
    table = pd.crosstab(tags["cluster"], tags["dark_scene"].map({True: "dark", False: "not dark"}))
    return disclosure.with_totals(table)


def cluster_dark_and_glare(tags: pd.DataFrame) -> pd.DataFrame:
    """Scenarios that are both dark-looking and glare-looking, by scenario type."""
    both = tags.loc[tags["dark_scene"] & tags["glare_scene"], "cluster"]
    return both.value_counts().reindex(list(taxonomy.CLUSTERS), fill_value=0).to_frame("dark and glare")
