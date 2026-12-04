"""Figures for the results notebook.

Every function returns the figure and draws nothing to the screen; the notebook calls
``plt.show()``. Every title goes through the ``tag`` function so a synthetic run is
labelled on every figure. Colours follow the entity, never its rank: a model has the same
colour in every chart (the kinematic floor is neutral grey and dashed).

Axes: x forward and y left in metres in the ego frame at t = 0; the map views flip y so
that left is on the left of the page. Ported from the notebook's inline cells with
behaviour unchanged.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from e2egate.data import disclosure
from e2egate.gate.decisions import FailureTransition
from e2egate.report import plots as report_plots
from e2egate.results.analysis import (
    RFS_FLOOR,
    STATUS_NAMES,
    Example,
    PairedSummary,
    pool_small_failures,
    shown_failure_pct,
    shown_routing,
)
from e2egate.results.config import ResultsConfig

TagFn = Callable[[str], str]


@dataclass(frozen=True)
class _Colors:
    ink: str
    ink2: str
    grid: str
    axis: str
    blue: str  # champion
    orange: str  # candidate
    aqua: str  # replicate
    gray: str  # kinematic floor

    @property
    def status(self) -> dict[str, str]:
        """Colour of each failure status (see ``analysis.STATUS_NAMES``)."""
        return dict(zip(STATUS_NAMES, (self.gray, self.orange, self.blue, self.axis), strict=True))


def _colors(cfg: ResultsConfig) -> _Colors:
    p, r = cfg.palette, cfg.roles
    return _Colors(
        p.ink,
        p.ink2,
        p.grid,
        p.axis,
        r["champion"].color,
        r["candidate"].color,
        r["replicate"].color,
        r["kinematic"].color,
    )


def apply_style(cfg: ResultsConfig) -> None:
    """Set the matplotlib defaults used by every results figure."""
    c = _colors(cfg)
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": c.axis,
            "axes.labelcolor": c.ink2,
            "axes.titlecolor": c.ink,
            "xtick.color": c.ink2,
            "ytick.color": c.ink2,
            "text.color": c.ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": c.grid,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.dpi": cfg.plots.screen_dpi,
            "savefig.dpi": cfg.plots.save_dpi,
        }
    )


def make_tag(real: bool) -> TagFn:
    """Title function: unchanged on real data, prefixed ``[SYNTHETIC]`` otherwise."""
    return (lambda title: title) if real else (lambda title: f"[SYNTHETIC] {title}")


def headline(ax, tag: TagFn, main: str, sub: str | None = None) -> None:
    """Tagged title, with an optional grey subtitle line above the axes."""
    ax.set_title(tag(main), pad=22 if sub else 8)
    if sub:  # the subtitle takes the secondary ink colour that apply_style sets for tick labels
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=mpl.rcParams["xtick.color"], va="bottom")


def hbox(ax, data, labels, cfg: ResultsConfig) -> None:
    """Horizontal box plot in the house style (box = middle half, line = median)."""
    c = _colors(cfg)
    bp = ax.boxplot(
        data,
        orientation="horizontal",
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        widths=0.6,
        medianprops=dict(color=c.ink, lw=1.4),
    )
    for patch in bp["boxes"]:
        patch.set(facecolor=cfg.palette.box_face, edgecolor=c.ink2, lw=1)
    for part in ("whiskers", "caps"):
        for line in bp[part]:
            line.set(color=c.ink2, lw=1)
    ax.grid(axis="y", visible=False)


def save_aggregate(fig: Figure, directory: Path, name: str, cfg: ResultsConfig) -> Path:
    """Write an aggregate figure as ``directory/name.png`` (never a per-scenario one)."""
    path = Path(directory) / f"{name}.png"
    fig.savefig(path, dpi=cfg.plots.save_dpi, bbox_inches="tight", facecolor="white")
    return path


def bucket_sizes_plot(
    sizes: pd.Series, safety_buckets: Sequence[str], n_pass_min: int, cfg: ResultsConfig, tag: TagFn
) -> Figure:
    """Scenarios per bucket, safety-critical buckets starred, with the PASS floor drawn."""
    c = _colors(cfg)
    order = sizes.sort_values()
    labels = [f"{b} *" if b in safety_buckets else b for b in order.index]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.barh(labels, order.values, color=c.blue, height=0.62)
    for y, n in enumerate(order.values):
        ax.text(n + 1.5, y, f"{n}" if n else "0 (absent from this split)", va="center", fontsize=9, color=c.ink2)
    ax.axvline(n_pass_min, color=c.ink2, lw=1, ls=":")
    ax.text(
        n_pass_min + 2,
        1.0,
        f"n_pass_min = {n_pass_min}\ngroups below this line\ncannot be certified PASS",
        fontsize=8.5,
        color=c.ink2,
        va="center",
    )
    ax.set_xlabel("scenarios")
    ax.grid(axis="y", visible=False)
    headline(ax, tag, "Scenarios per bucket", "* safety-critical bucket (must PASS for a SHIP recommendation)")
    return fig


def routing_heatmap(counts: pd.DataFrame, pct: pd.DataFrame, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Routing-command mix per bucket (rows sum to 100%); small cells get no value or colour."""
    visible, labels = shown_routing(counts)
    shown = visible.loc[pct.index, pct.columns]
    labels = labels.loc[pct.index, pct.columns]
    shown.index = [f"{b} (n={int(counts.loc[b].sum())})" for b in pct.index]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("seq_blue", list(cfg.palette.seq_blue))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sns.heatmap(
        shown,
        annot=True,
        fmt=".0f",
        cmap=cmap,
        vmin=0,
        vmax=100,
        linewidths=2,
        linecolor="white",
        cbar_kws=dict(label="% of the bucket"),
        ax=ax,
        annot_kws=dict(fontsize=9),
    )
    for row, col in zip(*np.nonzero(labels.to_numpy() != ""), strict=True):
        ax.text(col + 0.5, row + 0.5, labels.iloc[row, col], ha="center", va="center", fontsize=9)
    ax.set_xlabel("routing command given to the driver")
    ax.set_ylabel("")
    ax.grid(False)
    headline(
        ax,
        tag,
        "Routing command mix by bucket",
        "row = bucket; blank-coloured cells are hidden (small counts, or needed to protect one)",
    )
    return fig


def ego_speed_plot(index: pd.DataFrame, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Ego speed at the decision moment: histogram of everything, box plot per bucket."""
    c = _colors(cfg)
    speed_order = index.groupby("cluster")["ego_speed_mps"].median().sort_values().index.tolist()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.3]))
    sns.histplot(index["ego_speed_mps"], bins=30, color=c.blue, edgecolor="white", ax=ax1)
    ax1.set_xlabel("speed at the decision moment (m/s)")
    ax1.set_ylabel("scenarios")
    headline(ax1, tag, "Ego speed, all scenarios")
    data = [index.loc[index["cluster"] == b, "ego_speed_mps"].to_numpy() for b in speed_order]
    hbox(ax2, data, speed_order, cfg)
    ax2.set_xlabel("speed at the decision moment (m/s)")
    headline(ax2, tag, "Ego speed by bucket", "box = middle half, line = median, whiskers = 1.5 x IQR")
    fig.tight_layout()
    return fig


def future_paths_plot(
    feat: pd.DataFrame, paths: Mapping[str, dict], hist_s: float, horizon_s: float, cfg: ResultsConfig, tag: TagFn
) -> Figure:
    """The driver's path over the horizon, one thin line per scenario, coloured by routing command."""
    c = _colors(cfg)
    routes = feat["routing"].value_counts().index.tolist()
    route_color = dict(zip(routes[:3], [c.blue, c.orange, c.aqua], strict=False))
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    for sid, route in zip(feat["scenario_id"], feat["routing"], strict=True):
        p = paths[sid]
        ax.plot(p["gt"][:, 0], p["gt"][:, 1], color=route_color.get(route, c.gray), alpha=0.18, lw=0.9)
        ax.plot(p["hist"][:, 0], p["hist"][:, 1], color=c.gray, alpha=0.08, lw=0.7)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("forward distance (m)")
    ax.set_ylabel("lateral offset (m, left +)")
    handles = [plt.Line2D([], [], color=route_color.get(r, c.gray), lw=2.5, label=r) for r in routes[:3]]
    handles.append(plt.Line2D([], [], color=c.gray, lw=2.5, label=f"past {hist_s:g} s of driving"))
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        title="coloured by routing command",
        title_fontsize=9,
    )
    headline(
        ax,
        tag,
        f"The driver's path over the next {horizon_s:g} s, one thin line per scenario",
        f"{len(feat)} scenarios overlaid, ego frame at the decision moment, drawn to scale",
    )
    return fig


def cv_miss_plot(feat: pd.DataFrame, horizon_s: float, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """How far the driver went versus constant speed, and the constant-velocity miss against raters."""
    c = _colors(cfg)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.scatter(feat["speed0"] * feat["horizon_s"], feat["gt_forward_m"], s=14, color=c.blue, alpha=0.5, linewidths=0)
    lim = [0, max(feat["speed0"].mul(feat["horizon_s"]).max(), feat["gt_forward_m"].max()) * 1.05]
    ax1.plot(lim, lim, color=c.ink2, ls="--", lw=1)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_xlabel("speed now x horizon (m): where constant speed would land")
    ax1.set_ylabel("forward distance the driver actually covered (m)")
    headline(ax1, tag, "How far did the driver actually go?", "points on the dashed line = constant speed")

    cv_order = feat.groupby("cluster")["cv_miss_rater_m"].median().sort_values().index.tolist()
    data = [feat.loc[feat["cluster"] == b, "cv_miss_rater_m"].dropna().to_numpy() for b in cv_order]
    hbox(ax2, data, cv_order, cfg)
    ax2.set_xlabel(f"miss of a constant-velocity guess at {horizon_s:g} s, nearest rater trajectory (m)")
    headline(
        ax2, tag, "Constant-velocity miss against the raters, by bucket", "this is the target the metric scores against"
    )
    fig.tight_layout()
    return fig


def examples_plot(
    examples: Sequence[Example], paths: Mapping[str, dict], hist_s: float, cfg: ResultsConfig, tag: TagFn
) -> Figure:
    """Anonymous example scenarios in map view (forward up, left on the left); no scenario IDs."""
    c = _colors(cfg)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8.2))
    for ex, ax in zip(examples, axes.ravel(), strict=False):
        p = paths[ex.scenario_id]
        ax.plot(-p["hist"][:, 1], p["hist"][:, 0], color=c.gray, lw=2, label=f"past {hist_s:g} s")
        for k, (score, rp) in enumerate(p["raters"]):
            ax.plot(-rp[:, 1], rp[:, 0], color=c.orange, lw=1.1, alpha=0.8)
            # stagger the labels so raters who agree do not print on top of each other
            ax.annotate(
                f"{score:g}",
                (-rp[-1, 1], rp[-1, 0]),
                xytext=(7, 4 - 11 * k),
                textcoords="offset points",
                fontsize=8,
                color=c.orange,
            )
        ax.plot(-p["gt"][:, 1], p["gt"][:, 0], color=c.blue, lw=2.2, label="what the driver did")
        ax.plot([], [], color=c.orange, lw=1.1, label="rater trajectories (score at the end)")
        ax.plot(0, 0, marker="o", color=c.ink, ms=5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(tag(f"Example {ex.letter}") + f"\n{ex.bucket}", fontsize=10)
        ax.set_xlabel("lateral (m, left on the left)")
        ax.set_ylabel("forward (m)")
    axes.ravel()[0].legend(loc="lower left", fontsize=8)
    for ax in axes.ravel()[len(examples) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def rater_agreement_plot(feat: pd.DataFrame, scores: np.ndarray, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Rater endpoint spread by bucket, and the histogram of rater scores."""
    c = _colors(cfg)
    spread_order = feat.groupby("cluster")["rater_spread_m"].median().sort_values().index.tolist()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    data = [feat.loc[feat["cluster"] == b, "rater_spread_m"].dropna().to_numpy() for b in spread_order]
    hbox(ax1, data, spread_order, cfg)
    ax1.set_xlabel("average distance between the raters' endpoints (m)")
    headline(ax1, tag, "How much do the raters disagree?", "larger = the three raters wanted different things")
    whole_numbers = bool(np.allclose(scores, np.round(scores)))
    score_bins = np.arange(-0.5, 10.6, 1.0) if whole_numbers else np.arange(0, 10.6, 0.5)
    sns.histplot(scores, bins=score_bins, color=c.blue, edgecolor="white", ax=ax2)
    ax2.set_xlabel("score a rater gave to a rater trajectory")
    ax2.set_ylabel("rater trajectories")
    headline(
        ax2,
        tag,
        "Rater scores",
        f"{len(scores)} rater trajectories" + (", whole-number scores" if whole_numbers else ""),
    )
    fig.tight_layout()
    return fig


def rfs_ecdf_plot(scored: Mapping[str, pd.DataFrame], cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Empirical CDF of RFS for every available role."""
    c = _colors(cfg)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for role, df in scored.items():
        spec = cfg.roles[role]
        sns.ecdfplot(data=df, x="rfs", ax=ax, color=spec.color, linestyle=spec.linestyle, lw=2, label=spec.label)
    ax.axvline(RFS_FLOOR, color=c.ink2, lw=1, ls=":")
    ax.text(
        RFS_FLOOR + 0.08,
        0.97,
        "RFS floor 4.0 (unparseable, or\noutside every rater's tolerance)",
        fontsize=8.5,
        color=c.ink2,
        va="top",
    )
    ax.set_xlim(3.8, 10.2)
    ax.set_xlabel("RFS (0 to 10)")
    ax.set_ylabel("share of scenarios scoring at or below x")
    ax.legend(loc="lower right")
    headline(
        ax,
        tag,
        "Score distribution by model",
        "a curve further right/lower = higher scores; the jump at 4.0 is mass on the floor",
    )
    return fig


def rfs_by_bucket_plot(
    cis: pd.DataFrame,
    bucket_order: Sequence[str],
    sizes: pd.Series,
    roles: Sequence[str],
    cfg: ResultsConfig,
    tag: TagFn,
) -> Figure:
    """Mean RFS per bucket and role with 95% bootstrap intervals (``analysis.bucket_mean_cis``)."""
    offsets = dict(zip(roles, np.linspace(-0.22, 0.22, len(roles)) if len(roles) > 1 else [0.0], strict=True))
    position = {b: i for i, b in enumerate(bucket_order)}
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for r in cis.itertuples():
        color = cfg.roles[r.role].color
        ax.errorbar(
            r.mean_rfs,
            position[r.bucket] + offsets[r.role],
            xerr=[[r.mean_rfs - r.lo], [r.hi - r.mean_rfs]],
            fmt="o",
            ms=5.5,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=0,
        )
    ax.set_yticks(range(len(bucket_order)))
    ax.set_yticklabels([f"{b} (n={sizes[b]})" for b in bucket_order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean RFS, with 95% bootstrap interval")
    ax.legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=cfg.roles[r].color, label=cfg.roles[r].label) for r in roles
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=len(roles),
    )
    headline(
        ax,
        tag,
        "Mean score by bucket",
        "intervals widen as buckets shrink; they are not corrected for multiple comparisons",
    )
    return fig


def score_by_speed_plot(labels: Sequence[str], table: pd.DataFrame, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Mean RFS per ego-speed quartile and role (``analysis.speed_quartile_cis``)."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for role, rows in table.groupby("role", sort=False):
        spec = cfg.roles[role]
        means = rows["mean"].to_numpy()
        ax.errorbar(
            rows["position"].to_numpy(),
            means,
            yerr=[means - rows["lo"].to_numpy(), rows["hi"].to_numpy() - means],
            color=spec.color,
            ls=spec.linestyle,
            marker="o",
            ms=5,
            lw=2,
            elinewidth=1,
            capsize=0,
            label=spec.label,
        )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("ego speed at the decision moment (m/s), in quartiles of the data")
    ax.set_ylabel("mean RFS")
    ax.legend(loc="best")
    headline(ax, tag, "Score by ego speed", "same scenarios, grouped by how fast the car was going")
    return fig


def failures_by_bucket_plot(fail_pct: pd.DataFrame, sizes: pd.Series, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Parse-failure percentage per bucket, champion to candidate (``analysis.failure_rate_by_bucket``)."""
    c = _colors(cfg)
    fail_pct, sizes = pool_small_failures(fail_pct, sizes)
    visible, labels = shown_failure_pct(fail_pct, sizes)
    champ, cand = visible["failure_flag_champion"], visible["failure_flag_candidate"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ypos = np.arange(len(fail_pct))
    ax.hlines(ypos, champ, cand, color=c.axis, lw=2)
    for values, color, role in ((champ, c.blue, "champion"), (cand, c.orange, "candidate")):
        known = values.notna().to_numpy()
        ax.scatter(values[known], ypos[known], color=color, s=48, zorder=3, label=cfg.roles[role].label)
    for y, row in enumerate(labels.itertuples(index=False)):
        notes = [f"{name} {text}" for name, text in zip(("champion", "candidate"), row, strict=True) if text]
        if notes:
            ax.text(
                1.01, y, ", ".join(notes), transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=c.ink2
            )
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{b} (n={sizes[b]})" for b in fail_pct.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("scenarios with no parseable answer (%)")
    ax.legend(loc="lower right")
    headline(ax, tag, "Parse failures by bucket", "each row: champion (blue) to candidate (orange)")
    return fig


def _status_panel(ax, ft: FailureTransition, cfg: ResultsConfig, tag: TagFn) -> None:
    c = _colors(cfg)
    vals = [ft.both_parsed, ft.treatment_only_failed, ft.control_only_failed, ft.both_failed]
    row = pd.DataFrame([vals], columns=list(STATUS_NAMES))
    row["Total"] = sum(vals)  # one row, so a Total column only: a Total row would repeat it
    safe = disclosure.suppress_counts(row).iloc[0][list(STATUS_NAMES)]
    hidden = safe.isin([disclosure.HIDDEN, disclosure.WITHHELD]).to_numpy()
    widths = [0 if h else v for v, h in zip(vals, hidden, strict=True)]
    texts = [str(s) if h else str(v) for v, s, h in zip(vals, safe, hidden, strict=True)]
    bars = ax.barh(list(STATUS_NAMES[::-1]), widths[::-1], color=[c.status[n] for n in STATUS_NAMES[::-1]], height=0.6)
    bars[0].set_hatch("//")
    bars[0].set_edgecolor("white")
    for y, (width, text) in enumerate(zip(widths[::-1], texts[::-1], strict=True)):
        ax.text(width + max(vals) * 0.01, y, text, va="center", fontsize=9, color=c.ink2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("scenarios")
    headline(
        ax,
        tag,
        "Who failed to answer?",
        f"exact sign test on the {ft.n_discordant} discordant scenarios: p = {ft.binom_p:.2g}",
    )


def _quality_reliability_panel(ax, ps: PairedSummary, cfg: ResultsConfig, tag: TagFn) -> None:
    c = _colors(cfg)
    both, allv, ci_both, ci_all = ps.both, ps.all_scenarios, ps.ci_both, ps.ci_all
    ax.axvline(0, color=c.ink2, lw=1)
    ax.errorbar(
        allv.mean(),
        1,
        xerr=[[allv.mean() - ci_all[0]], [ci_all[1] - allv.mean()]],
        fmt="o",
        ms=7,
        color=c.orange,
        elinewidth=1.6,
    )
    ax.errorbar(
        both.mean(),
        0,
        xerr=[[both.mean() - ci_both[0]], [ci_both[1] - both.mean()]],
        fmt="o",
        ms=7,
        color=c.gray,
        elinewidth=1.6,
    )
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"both parsed (n={len(both)})", f"all scenarios (n={len(allv)})"])
    ax.set_ylim(-0.7, 1.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean paired RFS difference, candidate minus champion (95% interval)")
    headline(ax, tag, "Quality vs reliability", "the headline difference vs the difference where both answered")


def failure_transitions_plot(ft: FailureTransition, ps: PairedSummary, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Who failed to answer, and the paired difference with and without those scenarios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    _status_panel(ax1, ft, cfg, tag)
    _quality_reliability_panel(ax2, ps, cfg, tag)
    fig.tight_layout()
    return fig


def paired_difference_plot(pair: pd.DataFrame, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Histogram of the paired difference by failure status, and champion against candidate RFS."""
    c = _colors(cfg)
    colors = c.status
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    bins = np.arange(-6.25, 6.5, 0.5)
    groups = [pair.loc[pair["status"] == s, "d"].to_numpy() for s in STATUS_NAMES]
    ax1.hist(
        groups,
        bins=bins,
        stacked=True,
        color=[colors[s] for s in STATUS_NAMES],
        edgecolor="white",
        linewidth=0.6,
        label=list(STATUS_NAMES),
    )
    ax1.axvline(0, color=c.ink2, lw=1)
    ax1.set_xlabel("paired RFS difference (candidate minus champion)")
    ax1.set_ylabel("scenarios")
    ax1.legend(loc="upper left", fontsize=8.5)
    headline(ax1, tag, "Distribution of the paired difference", "colored by which model failed to answer")
    rng = np.random.default_rng(0)
    for s in STATUS_NAMES:
        sub = pair[pair["status"] == s]
        ax2.scatter(
            sub["rfs_champion"] + rng.normal(0, 0.04, len(sub)),
            sub["rfs_candidate"] + rng.normal(0, 0.04, len(sub)),
            s=16,
            alpha=0.6,
            linewidths=0,
            color=colors[s],
        )
    ax2.plot([3.7, 10.3], [3.7, 10.3], color=c.ink2, ls="--", lw=1)
    ax2.set_xlim(3.7, 10.3)
    ax2.set_ylim(3.7, 10.3)
    ax2.set_aspect("equal")
    ax2.set_xlabel("champion RFS")
    ax2.set_ylabel("candidate RFS")
    headline(ax2, tag, "Scenario by scenario", "below the dashed line = candidate scored lower")
    fig.tight_layout()
    return fig


def _width_panel(ax, tested: pd.DataFrame, k: float, cfg: ResultsConfig, tag: TagFn) -> None:
    c = _colors(cfg)
    ax.scatter(tested["n"], tested["width"], s=34, color=c.blue, zorder=3)
    grid_n = np.linspace(max(tested["n"].min() * 0.8, 1), tested["n"].max() * 1.1, 200)
    ax.plot(grid_n, k / np.sqrt(grid_n), color=c.ink2, ls="--", lw=1.2)
    ax.text(
        0.97,
        0.93,
        "dashed line: width proportional to 1/sqrt(n)",
        transform=ax.transAxes,
        ha="right",
        fontsize=8.5,
        color=c.ink2,
    )
    for j, (_, r) in enumerate(tested.sort_values("n").iterrows()):
        right = j % 2 == 0  # alternate sides so neighbouring labels do not collide
        ax.annotate(
            r["group"],
            (r["n"], r["width"]),
            xytext=(5, 5) if right else (-5, -12),
            textcoords="offset points",
            ha="left" if right else "right",
            fontsize=7.5,
            color=c.ink2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("scenarios in the group (log scale)")
    ax.set_ylabel("width of the 12-way-corrected interval (RFS)")
    headline(ax, tag, "Interval width vs sample size", "doubling the data narrows an interval by about 30%")


def width_mde_plot(tested: pd.DataFrame, k: float, delta: float, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """Interval width against group size, and each group's minimum detectable effect."""
    c = _colors(cfg)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    _width_panel(ax1, tested, k, cfg, tag)
    finite = tested[np.isfinite(tested["mde"])].sort_values("mde")
    ax2.barh(finite["group"], finite["mde"], color=c.blue, height=0.6)
    ax2.axvline(delta, color=c.ink2, ls=":", lw=1.2)
    n_inf = int((~np.isfinite(tested["mde"])).sum())
    ax2.set_xlabel("smallest regression this group could reliably detect (RFS, 80% power)")
    ax2.grid(axis="y", visible=False)
    headline(
        ax2,
        tag,
        "Minimum detectable effect",
        f"dotted line = the {delta} margin; "
        + (f"{n_inf} group(s) with no finite MDE not drawn" if n_inf else "all tested groups shown"),
    )
    fig.tight_layout()
    return fig


def false_pass_plot(sim: pd.DataFrame, nominal_pct: float, n_pass_min: int, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """False-PASS and false-FAIL rate against group size (``analysis.false_pass_simulation``)."""
    c = _colors(cfg)
    floor = 0.05  # a rate of exactly 0 cannot be drawn on a log axis; draw it at 0.05%
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(
        sim["n"],
        (sim["false_pass"] * 100).clip(lower=floor),
        color=c.blue,
        marker="o",
        lw=2,
        label="false PASS (said safe, was not)",
    )
    ax.plot(sim["n"], (sim["false_fail"] * 100).clip(lower=floor), color=c.orange, marker="o", lw=2, label="false FAIL")
    ax.axhline(nominal_pct, color=c.ink2, ls=":", lw=1)
    ax.text(18, nominal_pct * 0.66, "nominal rate (about 0.2%)", ha="left", fontsize=8.5, color=c.ink2)
    ax.axvline(n_pass_min, color=c.ink2, ls="--", lw=1)
    ax.text(n_pass_min * 1.07, 30, f"n_pass_min = {n_pass_min}", fontsize=8.5, color=c.ink2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sim["n"])
    ax.set_xticklabels(sim["n"])
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}%" for t in ticks])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel("scenarios in the group (log scale)")
    ax.set_ylabel("error rate at the margin (log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    headline(
        ax,
        tag,
        "Why small groups cannot be certified",
        "the true mean sits exactly on the margin; 800 simulated groups per size",
    )
    return fig


def gate_forest_plot(table: pd.DataFrame, delta: float, cfg: ResultsConfig, tag: TagFn) -> Figure:
    """The gate's forest plot (``e2egate.report.plots.forest_plot``) inside a tagged figure,
    so a synthetic run's title carries the ``[SYNTHETIC]`` tag like every other figure."""
    with tempfile.TemporaryDirectory(prefix="e2egate_forest_") as tmp:
        image = plt.imread(report_plots.forest_plot(table, delta, Path(tmp) / "forest.png"))
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(8.0, 8.0 * height / width + 0.4), dpi=cfg.plots.screen_dpi)
    ax.imshow(image)
    ax.axis("off")
    ax.set_title(tag("Gate verdict per group: candidate minus champion"), loc="left")
    return fig
