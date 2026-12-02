"""Correlation inside groups and bootstrap intervals that resample whole groups."""

from __future__ import annotations

import numpy as np
import pandas as pd

from e2egate.data import taxonomy

INTERVAL_COLUMNS = ["scenario type", "n", "mean speed (m/s)", "ci_low", "ci_high"]


def intraclass_correlation(values: np.ndarray, groups: np.ndarray, min_group_size: int) -> tuple[float, float]:
    """One-way intraclass correlation for unbalanced groups.

    Args:
        values: observations (NaN entries are dropped).
        groups: group label per observation (e.g. source shard).
        min_group_size: groups smaller than this are ignored.

    Returns:
        (ICC clipped at 0, mean size of the groups used). 0 means independent.
        With fewer than two usable groups the ICC is 0.
    """
    ok = ~np.isnan(values)
    x, g = values[ok], groups[ok]
    members = [x[g == s] for s in np.unique(g) if (g == s).sum() >= min_group_size]
    k, total = len(members), sum(len(a) for a in members)
    if k < 2 or total <= k:  # one group, or every group has a single member: no within-group variance
        return 0.0, float(total) if k < 2 else total / k
    grand = np.concatenate(members).mean()
    msb = sum(len(a) * (a.mean() - grand) ** 2 for a in members) / (k - 1)
    msw = sum(((a - a.mean()) ** 2).sum() for a in members) / (total - k)
    m0 = (total - sum(len(a) ** 2 for a in members) / total) / (k - 1)
    denominator = msb + (m0 - 1) * msw
    if denominator <= 0:  # constant values: no variance at all, so nothing is shared
        return 0.0, total / k
    return max((msb - msw) / denominator, 0.0), total / k


def group_mean_intervals(
    values: np.ndarray,
    cluster: pd.Series,
    sequence: pd.Series,
    resamples: int,
    percentiles: tuple[float, float],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Mean of ``values`` per scenario type with a bootstrap interval over whole sequences.

    Whole recording sequences (not scenarios) are resampled with replacement, so
    scenarios from one sequence stay together. Types are visited in the canonical
    order and share ``rng``, so results depend on that order.

    Returns:
        Table indexed by scenario type with n, mean, ci_low, ci_high (rounded to 2
        decimals); a type with no scenarios has n = 0 and NaN statistics.
    """
    sequence_codes = pd.factorize(sequence)[0]
    rows: list[tuple] = []
    for name in taxonomy.CLUSTERS:
        in_type = ((cluster == name).to_numpy()) & ~np.isnan(values)  # a missing value is not an observation
        if in_type.sum() == 0:
            rows.append((name, 0, np.nan, np.nan, np.nan))
            continue
        x, seq = values[in_type], pd.factorize(sequence_codes[in_type])[0]
        sums, counts = np.bincount(seq, weights=x), np.bincount(seq)
        pick = rng.integers(0, len(sums), size=(resamples, len(sums)))
        means = sums[pick].sum(1) / counts[pick].sum(1)
        rows.append((name, int(in_type.sum()), x.mean(), *np.percentile(means, list(percentiles))))
    return pd.DataFrame(rows, columns=INTERVAL_COLUMNS).set_index("scenario type").round(2)
