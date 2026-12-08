"""Results analysis: summaries, paired differences, failure transitions and the
false-PASS simulation behind the results notebook.

Ported from the notebook's inline cells with behaviour unchanged. Everything here
returns data (frames, arrays, small dataclasses); drawing lives in
``e2egate.results.plots``.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from e2egate.data import cache, disclosure, taxonomy
from e2egate.gate import decisions
from e2egate.gate import stats as gate_stats

RFS_FLOOR = 4.0
FLOOR_TOLERANCE = 1e-9
STATUS_NAMES = ("both parsed", "only candidate failed", "only champion failed", "both failed")
EXAMPLE_BUCKET_CANDIDATES = (
    "Intersection",
    "Pedestrians",
    "Cyclists",
    "Construction",
    "Cut-ins",
    "Foreign Object Debris",
)
EXAMPLE_LETTERS = "ABCDEF"
SPEED_QUARTILES = 4
SPEED_CI_SEED = 7
BOOTSTRAP_RESAMPLES = 2000

# False-PASS simulation: paired differences that are mostly 0, with a few +/-3
# parse-failure swings and a small Gaussian remainder (illustrative, not universal).
P_ZERO, P_UP, P_DOWN = 0.60, 0.04, 0.10
SWING = 3.0
GAUSS_SD = 0.5
SIM_SIZES = (5, 10, 15, 30, 60, 120, 240)
SIM_REPS = 800
SIM_BOOTSTRAP_RESAMPLES = 500


def bootstrap_mean_ci(x, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of ``x``."""
    x = np.asarray(x, dtype=float)
    if len(x) == 1:  # every resample is the single value; the gate's interval needs n >= 2
        return float(x[0]), float(x[0])
    ci = gate_stats.percentile_mean_ci(x, 0.95, n_resamples, np.random.default_rng(seed))
    return ci.lo, ci.hi


def path_length(points: np.ndarray) -> float:
    """Length of a polyline given as an (n, 2) array."""
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def summarize(df: pd.DataFrame) -> pd.Series:
    """Headline numbers for one model's scored predictions."""
    failed = df["failure_flag"].astype(bool)
    parsed = df[~failed]
    return pd.Series(
        {
            "scenarios": len(df),
            "mean RFS": df["rfs"].mean(),
            "median RFS": df["rfs"].median(),
            "share at 4.0 floor": (df["rfs"] <= RFS_FLOOR + FLOOR_TOLERANCE).mean(),
            "parse failures": failed.mean(),
            "mean RFS, parsed only": parsed["rfs"].mean() if len(parsed) else np.nan,
        }
    )


def bucket_sizes(index: pd.DataFrame) -> pd.Series:
    """Scenarios per bucket in canonical bucket order (0 for absent buckets)."""
    return index["cluster"].value_counts().reindex(list(taxonomy.CLUSTERS), fill_value=0)


def bucket_table(index: pd.DataFrame) -> pd.DataFrame:
    """Per-bucket size, ego-speed quartiles and rater-label share, in canonical bucket order."""
    table = (
        index.groupby("cluster")
        .agg(
            n=("scenario_id", "size"),
            median_speed_mps=("ego_speed_mps", "median"),
            speed_q25=("ego_speed_mps", lambda s: s.quantile(0.25)),
            speed_q75=("ego_speed_mps", lambda s: s.quantile(0.75)),
            rater_labelled=("has_rater_labels", "mean"),
        )
        .reindex(list(taxonomy.CLUSTERS))
        .fillna({"n": 0})
    )
    table["share"] = table["n"] / table["n"].sum()
    return table


def routing_mix(index: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(counts, row percentages) of routing command by bucket, biggest bucket first."""
    counts = pd.crosstab(index["cluster"], index["routing_command"])
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    return counts, counts.div(counts.sum(axis=1), axis=0) * 100


def _publishable(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` suppressed with totals, in sorted order; every cell withheld when no
    pattern of withholding can protect it (fail closed rather than draw it)."""
    canonical = table.sort_index().sort_index(axis=1)
    try:
        safe = disclosure.suppress_counts(disclosure.with_totals(canonical))
    except disclosure.SuppressionError:
        safe = pd.DataFrame(disclosure.WITHHELD, index=canonical.index, columns=canonical.columns)
    return safe.loc[table.index, table.columns]


def shown_routing(counts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(row percentages, labels) of the routing cross-tab that may be published.

    Cells the small-cell rule hides are NaN in the percentages and carry "<5" or
    "withheld" in the labels (empty string elsewhere). The cross-tab is suppressed in
    sorted order, as the audit notebook publishes it, so both hide the same cells;
    two different patterns for one table would undo each other.
    """
    safe = _publishable(counts)
    hidden = safe.isin([disclosure.HIDDEN, disclosure.WITHHELD])
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    return pct.mask(hidden), safe.where(hidden, "")


def shown_failure_pct(fail_pct: pd.DataFrame, sizes: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(percentages, labels) of per-bucket parse failures that may be published.

    A percentage next to a bucket size gives back the count, so each model's
    bucket-by-(failed, parsed) table is suppressed with totals. Hidden entries are
    NaN, with "<5" or "withheld" in the labels (empty string elsewhere).
    """
    n = sizes.loc[fail_pct.index]
    pct, labels = fail_pct.astype(float), pd.DataFrame("", index=fail_pct.index, columns=fail_pct.columns)
    for column in fail_pct.columns:
        failed = (fail_pct[column] / 100 * n).round().astype(int)
        safe = _publishable(pd.DataFrame({"failed": failed, "parsed": n - failed}))["failed"]
        hidden = safe.isin([disclosure.HIDDEN, disclosure.WITHHELD])
        pct[column] = pct[column].mask(hidden)
        labels[column] = safe.where(hidden, "")
    return pct, labels


def pool_small_failures(fail_pct: pd.DataFrame, sizes: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Merge every bucket with a failure count of 1 to 4 (either model) into one row.

    Hiding those cells one by one forces most of the column to be withheld too; a
    pooled row keeps the chart readable. Needs at least two such buckets.
    """
    n = sizes.loc[fail_pct.index]
    failed = fail_pct.mul(n, axis=0).div(100).round().astype(int)
    small = ((failed > 0) & (failed < disclosure.MIN_COUNT)).any(axis=1)
    if small.sum() < 2:
        return fail_pct, n
    label = f"{int(small.sum())} smaller buckets, pooled"
    total = int(n[small].sum())
    pooled = (failed[small].sum() / total * 100).to_frame(label).T
    return pd.concat([fail_pct[~small], pooled]), pd.concat([n[~small], pd.Series({label: total})])


def _xy(waypoints: Sequence[Mapping[str, float]]) -> np.ndarray:
    return np.array([[w["x"], w["y"]] for w in waypoints], dtype=float)


def _scenario_geometry(index_row: tuple[str, str, str], cache_root: Path) -> tuple[dict, dict]:
    """(feature row, path arrays) for one scenario, read without loading camera frames."""
    sid, cluster, route = index_row
    ego = json.loads(cache.ego_path(cache_root, sid).read_text(encoding="utf-8"))
    lab = json.loads(cache.labels_path(cache_root, sid).read_text(encoding="utf-8"))
    hist = ego["history"]
    hist_xy = _xy(hist)
    gt = lab["gt_trajectory"]["waypoints"]
    gt_xy = np.vstack([[0.0, 0.0], _xy(gt)])
    horizon = float(gt[-1]["t_offset_s"])
    v0 = float(hist[-1]["speed_mps"])
    guess = np.array([v0 * horizon, 0.0])  # keep going straight at the current speed
    raters, rater_ends, rater_miss = [], [], []
    for r in lab["rater_trajectories"]:
        wps = r["waypoints"]
        raters.append((float(r["score"]), np.vstack([[0.0, 0.0], _xy(wps)])))
        k = int(np.argmin([abs(w["t_offset_s"] - horizon) for w in wps]))  # rater point at the same time
        rater_ends.append([wps[k]["x"], wps[k]["y"]])
        rater_miss.append(float(np.hypot(wps[k]["x"] - guess[0], wps[k]["y"] - guess[1])))
    ends = np.array(rater_ends) if rater_ends else np.empty((0, 2))
    pair_d = [np.hypot(*(ends[i] - ends[j])) for i in range(len(ends)) for j in range(i + 1, len(ends))]
    row = dict(
        scenario_id=sid,
        cluster=cluster,
        routing=route,
        speed0=v0,
        horizon_s=horizon,
        hist_span_s=float(hist[-1]["t_offset_s"] - hist[0]["t_offset_s"]),
        gt_forward_m=gt_xy[-1, 0],
        gt_lateral_m=gt_xy[-1, 1],
        gt_path_len_m=path_length(gt_xy),
        rater_path_len_m=float(np.mean([path_length(rp) for _, rp in raters])) if raters else np.nan,
        cv_miss_driver_m=float(np.hypot(gt_xy[-1, 0] - guess[0], gt_xy[-1, 1] - guess[1])),
        cv_miss_rater_m=min(rater_miss) if rater_miss else np.nan,
        rater_spread_m=float(np.mean(pair_d)) if pair_d else np.nan,
        n_raters=len(raters),
    )
    return row, dict(hist=hist_xy, gt=gt_xy, raters=raters)


def scenario_features(index: pd.DataFrame, cache_root: Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Per-scenario geometry features and the ego-frame paths behind them.

    Returns ``(feat, paths)``; ``paths[scenario_id]`` holds ``hist`` and ``gt`` as (n, 2)
    arrays and ``raters`` as a list of ``(score, (n, 2) array)``.
    """
    rows, paths = [], {}
    for index_row in zip(index["scenario_id"], index["cluster"], index["routing_command"], strict=True):
        row, path = _scenario_geometry(index_row, cache_root)
        rows.append(row)
        paths[index_row[0]] = path
    return pd.DataFrame(rows), paths


def rater_scores(feat: pd.DataFrame, paths: Mapping[str, dict]) -> np.ndarray:
    """Every rater trajectory's score, in scenario order."""
    return np.array([s for sid in feat["scenario_id"] for s, _ in paths[sid]["raters"]])


@dataclass(frozen=True)
class Example:
    """One anonymous example scenario: a letter, its bucket and the scenario that stands for it."""

    letter: str
    bucket: str
    scenario_id: str


def pick_examples(feat: pd.DataFrame) -> list[Example]:
    """Six anonymous examples by a fixed rule: in each listed bucket, the scenario whose
    speed is closest to the bucket's median speed."""
    buckets = [b for b in EXAMPLE_BUCKET_CANDIDATES if (feat["cluster"] == b).any()]
    examples = []
    for letter, bucket in zip(EXAMPLE_LETTERS, buckets, strict=False):
        sub = feat[feat["cluster"] == bucket]
        pick = sub.iloc[(sub["speed0"] - sub["speed0"].median()).abs().argsort().iloc[0]]
        examples.append(Example(letter, bucket, str(pick["scenario_id"])))
    return examples


def paired_frame(champion: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Scenario-by-scenario pairs: both RFS values, ``d`` = candidate minus champion, and
    ``status`` (one of ``STATUS_NAMES``) saying which model failed to answer."""
    a = champion[["scenario_id", "cluster", "rfs", "failure_flag"]]
    b = candidate[["scenario_id", "rfs", "failure_flag"]]
    pair = a.merge(b, on="scenario_id", suffixes=("_champion", "_candidate"))
    pair["d"] = pair["rfs_candidate"] - pair["rfs_champion"]
    champ_failed, cand_failed = pair["failure_flag_champion"], pair["failure_flag_candidate"]
    pair["status"] = np.select(
        [~champ_failed & ~cand_failed, ~champ_failed & cand_failed, champ_failed & ~cand_failed],
        list(STATUS_NAMES[:3]),
        default=STATUS_NAMES[3],
    )
    return pair


def failure_rate_by_bucket(pair: pd.DataFrame, bucket_order: Sequence[str]) -> pd.DataFrame:
    """Percent of scenarios with no parseable answer, per model, in ``bucket_order``."""
    rate = pair.groupby("cluster")[["failure_flag_champion", "failure_flag_candidate"]].mean() * 100
    return rate.loc[[b for b in bucket_order if b in rate.index]]


def bucket_mean_cis(
    scored: Mapping[str, pd.DataFrame],
    roles: Sequence[str],
    bucket_order: Sequence[str],
    labels: Mapping[str, str],
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean RFS with a 95% bootstrap interval per role and bucket (buckets under 2 scenarios skipped).

    Rows are in role-then-bucket order. Each interval's bootstrap seed is
    ``zlib.crc32(f"{role}|{bucket}") ^ seed``: stable across processes and machines
    (unlike ``hash()`` of a string, which Python randomizes per process), different for
    every role and bucket, and moved as a whole by ``seed`` (the notebook passes the
    ``configs/results.yaml`` seed).
    """
    rows = []
    for role in roles:
        df = scored[role]
        for bucket in bucket_order:
            x = df.loc[df["cluster"] == bucket, "rfs"].to_numpy()
            if len(x) < 2:
                continue
            name_seed = zlib.crc32(f"{role}|{bucket}".encode()) ^ seed
            lo, hi = bootstrap_mean_ci(x, seed=name_seed)
            rows.append(dict(bucket=bucket, role=role, model=labels[role], n=len(x), mean_rfs=x.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def speed_quartile_cis(scored: Mapping[str, pd.DataFrame], index: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Mean RFS with a 95% bootstrap interval per role within each ego-speed quartile.

    Returns ``(bin labels, table)``; the table has ``role``, ``position`` (bin number),
    ``mean``, ``lo`` and ``hi``.
    """
    speed = index[["scenario_id", "ego_speed_mps"]].copy()
    speed["speed_bin"] = pd.qcut(speed["ego_speed_mps"], SPEED_QUARTILES, duplicates="drop")
    categories = speed["speed_bin"].cat.categories
    labels = [f"{max(iv.left, 0):.1f}-{iv.right:.1f}" for iv in categories]
    rows = []
    for role, df in scored.items():
        merged = df.merge(speed, on="scenario_id")
        for position, cat in enumerate(categories):
            x = merged.loc[merged["speed_bin"] == cat, "rfs"].to_numpy()
            lo, hi = bootstrap_mean_ci(x, seed=SPEED_CI_SEED)
            rows.append(dict(role=role, position=position, mean=x.mean(), lo=lo, hi=hi))
    return labels, pd.DataFrame(rows)


@dataclass(frozen=True)
class PairedSummary:
    """Paired differences for scenarios both models answered and for all scenarios, with intervals."""

    both: np.ndarray
    all_scenarios: np.ndarray
    ci_both: tuple[float, float]
    ci_all: tuple[float, float]


def paired_summary(pair: pd.DataFrame) -> PairedSummary:
    """Quality-versus-reliability view of the paired difference."""
    both = pair[pair["status"] == STATUS_NAMES[0]]["d"].to_numpy()
    everything = pair["d"].to_numpy()
    return PairedSummary(both, everything, bootstrap_mean_ci(both, seed=1), bootstrap_mean_ci(everything, seed=2))


def interval_width_table(gate_table: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Tested groups with their interval ``width``, and the median ``width * sqrt(n)`` constant."""
    tested = gate_table[gate_table["verdict"] != decisions.NO_TEST].copy()
    tested["width"] = tested["ci_hi"] - tested["ci_lo"]
    return tested, float(np.median(tested["width"] * np.sqrt(tested["n"])))


def realistic_d(rng: np.random.Generator, n: int, true_mean: float) -> np.ndarray:
    """``n`` paired differences shaped like the project's data, with mean ``true_mean``."""
    p_gauss = 1 - P_ZERO - P_UP - P_DOWN
    mu = (true_mean - (P_UP * SWING - P_DOWN * SWING)) / p_gauss
    u = rng.random(n)
    d = rng.normal(mu, GAUSS_SD, n)
    d = np.where(u < P_ZERO, 0.0, d)
    d = np.where((u >= P_ZERO) & (u < P_ZERO + P_UP), SWING, d)
    return np.where((u >= P_ZERO + P_UP) & (u < P_ZERO + P_UP + P_DOWN), -SWING, d)


def false_pass_simulation(
    delta: float,
    alpha: float,
    n_groups: int,
    sizes: Sequence[int] = SIM_SIZES,
    reps: int = SIM_REPS,
    seed: int = 0,
) -> pd.DataFrame:
    """How often the corrected interval wrongly says PASS or FAIL when the true mean sits on the margin.

    One row per group size ``n`` with ``false_pass`` and ``false_fail`` rates in [0, 1].
    """
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        n_pass = n_fail = 0
        for _ in range(reps):
            d = realistic_d(rng, n, -delta)
            ci = gate_stats.percentile_mean_ci(d, 1 - alpha / n_groups, SIM_BOOTSTRAP_RESAMPLES, rng)
            n_pass += ci.lo > -delta + FLOOR_TOLERANCE
            n_fail += ci.hi < -delta - FLOOR_TOLERANCE
        rows.append(dict(n=n, false_pass=n_pass / reps, false_fail=n_fail / reps))
    return pd.DataFrame(rows)
