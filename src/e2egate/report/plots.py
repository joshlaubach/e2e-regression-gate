"""Matplotlib rendering for the regression report (PLAN.md Section 7).

Two independently-callable, independently-testable plot functions;
render.py composes them, embeds them as sibling files (markdown) or
base64 data URIs (HTML), and adds the tables/prose around them. Agg
backend only -- there is no display in this environment or in CI, and
matplotlib.use() must run before pyplot's first import anywhere in the
process, hence it happens here, at module import time, in this module
alone.

Colors are the fixed "status" palette (never a themed/categorical
palette, since a verdict is a state, not a series): PASS=good,
FAIL=critical, INCONCLUSIVE=warning, NO-TEST=muted gray. Every colored
mark is also given its verdict as a direct text label, since the
warning/serious steps of that palette fall below 3:1 contrast on a
light surface by design -- color is a reinforcing channel here, never
the only one.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from e2egate.gate import decisions  # noqa: E402

VERDICT_COLORS: dict[str, str] = {
    decisions.PASS: "#0ca30c",
    decisions.FAIL: "#d03b3b",
    decisions.INCONCLUSIVE: "#e8960a",  # darker than the palette's own #fab219: this
    # plot's marks are thin lines/small dots on a white figure background, not
    # a filled area, so the lighter step reads as washed-out; the darker step
    # keeps the same hue family while staying legible at mark scale.
    decisions.NO_TEST: "#898781",
}

# Control/treatment are a genuine two-series identity encoding (which
# model produced this distribution), so they use the categorical
# palette, not the status one -- and deliberately skip green/red/amber
# (slots reserved for verdict color elsewhere in the same report) to
# avoid a color meaning "PASS" in one plot and "champion" in another.
CONTROL_COLOR = "#2a78d6"  # categorical slot 1 (blue)
TREATMENT_COLOR = "#4a3aa7"  # categorical slot 5 (violet)

_FIGSIZE_FOREST = (9.5, 6.5)
_FIGSIZE_DIST = (10.0, 4.5)
_DPI = 150
_GRID_COLOR = "#e1e0d9"
_AXIS_COLOR = "#c3c2b7"
_TEXT_COLOR = "#0b0b0b"
_MUTED_TEXT = "#52514e"


def _verdict_color(verdict: str) -> str:
    return VERDICT_COLORS.get(verdict, VERDICT_COLORS[decisions.NO_TEST])


def _style_axes(ax) -> None:
    """Shared, deterministic axis chrome: recessive gridlines, no top/
    right spines, muted tick color. Applied identically to every figure
    so repeated runs on the same data are visually stable."""
    ax.grid(axis="x", color=_GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(_AXIS_COLOR)
    ax.tick_params(colors=_MUTED_TEXT, labelsize=9)


def forest_plot(table_df: pd.DataFrame, delta: float, out_path: Path) -> Path:
    """One horizontal line per group (point estimate + CI), a vertical
    reference line at 0 (no effect) and another at -delta (the
    non-inferiority margin), verdict-colored. NO-TEST rows (NaN CI) are
    rendered as a plain gray marker plus an explicit "NO-TEST" label
    rather than silently vanishing from the plot.

    `table_df` is expected in e2egate.eval.buckets.GROUPS order (as
    returned by decisions.run_gate's .table); this function does not
    reorder it, so callers control presentation order.
    """
    out_path = Path(out_path)
    n_groups = len(table_df)
    fig, ax = plt.subplots(figsize=_FIGSIZE_FOREST)

    # Plot top-down in table order: first row (Overall) gets the
    # largest y so it renders at the top of the figure.
    y_positions = list(range(n_groups - 1, -1, -1))

    finite_vals = []
    for y, (_, row) in zip(y_positions, table_df.iterrows()):
        verdict = row["verdict"]
        color = _verdict_color(verdict)
        lo, hi, mean = row["ci_lo"], row["ci_hi"], row["mean_diff"]
        if verdict == decisions.NO_TEST or not np.isfinite(mean):
            ax.plot(0.0, y, marker="x", color=color, markersize=8, mew=2, zorder=3)
            ax.text(
                0.02, y, "  NO-TEST (insufficient data)", color=_MUTED_TEXT,
                fontsize=8, va="center", ha="left", transform=ax.get_yaxis_transform(),
            )
            continue
        finite_vals.extend([lo, hi])
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.5, solid_capstyle="round", zorder=2)
        ax.plot(mean, y, marker="o", color=color, markersize=7, zorder=3, markeredgecolor="white", markeredgewidth=0.8)
        n = int(row["n"]) if np.isfinite(row["n"]) else 0
        ax.text(
            1.02, y, f"{verdict}  (n={n})", color=_TEXT_COLOR, fontsize=8.5,
            va="center", ha="left", transform=ax.get_yaxis_transform(),
        )

    ax.axvline(0.0, color=_AXIS_COLOR, linestyle="--", linewidth=1.2, zorder=1)
    ax.axvline(-delta, color=_MUTED_TEXT, linestyle=":", linewidth=1.2, zorder=1)
    # Staggered top/bottom (rather than both near the top) so the two
    # reference-line labels never collide, regardless of how close
    # delta happens to sit to 0 on this run's x-scale.
    ax.text(0.0, n_groups - 0.15, "no effect", color=_MUTED_TEXT, fontsize=8, ha="center")
    ax.text(-delta, -1.05, f"-delta ({-delta:.2f})", color=_MUTED_TEXT, fontsize=8, ha="center")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(list(table_df["group"]), fontsize=9.5)
    ax.set_ylim(-1.4, n_groups + 0.3)

    if finite_vals:
        span = max(finite_vals) - min(finite_vals)
        pad = max(span * 0.12, 0.05)
        ax.set_xlim(min(finite_vals) - pad, max(finite_vals) + pad)
    ax.set_xlabel("RFS difference, candidate minus champion (simultaneous CI)", fontsize=9.5, color=_MUTED_TEXT)
    ax.set_title("Per-group treatment effect", fontsize=12, color=_TEXT_COLOR, loc="left")
    _style_axes(ax)
    ax.set_ylabel("")

    # Not tight_layout(): the verdict labels deliberately live outside
    # the axes box (drawn via the y-axis transform so they track each
    # row regardless of the x-data range), which tight_layout cannot
    # account for and warns about. bbox_inches="tight" at save time
    # crops correctly to every artist, labels included, without that
    # warning.
    fig.subplots_adjust(left=0.22, right=0.78, top=0.93, bottom=0.09)
    fig.savefig(out_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def score_distribution_plot(control_df: pd.DataFrame, treatment_df: pd.DataFrame, out_path: Path) -> Path:
    """Overall RFS distribution shift: an overlaid histogram and a
    paired boxplot, control (champion) vs treatment (candidate).
    `control_df`/`treatment_df` are scoring.SCORED_COLUMNS frames; only
    the `rfs` column is used, across all scenarios (Overall)."""
    out_path = Path(out_path)
    control_rfs = control_df["rfs"].to_numpy(dtype=float)
    treatment_rfs = treatment_df["rfs"].to_numpy(dtype=float)

    fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=_FIGSIZE_DIST)

    bins = np.linspace(4.0, 10.0, 25)
    ax_hist.hist(control_rfs, bins=bins, color=CONTROL_COLOR, alpha=0.55, label="champion (control)", edgecolor="white", linewidth=0.5)
    ax_hist.hist(treatment_rfs, bins=bins, color=TREATMENT_COLOR, alpha=0.55, label="candidate (treatment)", edgecolor="white", linewidth=0.5)
    ax_hist.set_xlabel("RFS", fontsize=9.5, color=_MUTED_TEXT)
    ax_hist.set_ylabel("scenario count", fontsize=9.5, color=_MUTED_TEXT)
    ax_hist.set_title("Overall RFS distribution", fontsize=11, color=_TEXT_COLOR, loc="left")
    ax_hist.legend(frameon=False, fontsize=8.5, labelcolor=_TEXT_COLOR)
    _style_axes(ax_hist)

    bp = ax_box.boxplot(
        [control_rfs, treatment_rfs],
        tick_labels=["champion", "candidate"],
        patch_artist=True,
        widths=0.5,
        medianprops={"color": _TEXT_COLOR, "linewidth": 1.5},
        whiskerprops={"color": _MUTED_TEXT},
        capprops={"color": _MUTED_TEXT},
        flierprops={"markeredgecolor": _MUTED_TEXT, "markersize": 4},
    )
    for patch, color in zip(bp["boxes"], (CONTROL_COLOR, TREATMENT_COLOR)):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)
    ax_box.set_ylabel("RFS", fontsize=9.5, color=_MUTED_TEXT)
    ax_box.set_title("Overall RFS spread", fontsize=11, color=_TEXT_COLOR, loc="left")
    ax_box.grid(axis="y", color=_GRID_COLOR, linewidth=0.8, zorder=0)
    ax_box.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_box.spines[spine].set_visible(False)
    ax_box.tick_params(colors=_MUTED_TEXT, labelsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)
    return out_path
