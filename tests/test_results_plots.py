"""Results figures (src/e2egate/results/plots.py): every function returns a tagged figure."""

from __future__ import annotations

import dataclasses
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from conftest import REPO_ROOT, SMALL_COUNTS
from e2egate.data import taxonomy
from e2egate.gate import config as gate_config
from e2egate.gate import decisions
from e2egate.results import analysis, loading, plots
from e2egate.results.config import load_results_config

PREFIX = "[SYNTHETIC] "


def tag(title: str) -> str:
    return f"{PREFIX}{title}"


def titles(fig: Figure) -> list[str]:
    found = []
    for ax in fig.axes:
        found += [ax.get_title(loc=loc) for loc in ("left", "center", "right")]
    return [t for t in found if t]


def assert_tagged_figure(fig) -> None:
    assert isinstance(fig, Figure)
    assert titles(fig), "the figure has no title at all"
    assert all(t.startswith(PREFIX) for t in titles(fig)), titles(fig)
    plt.close(fig)


@pytest.fixture(scope="module")
def cfg():
    return dataclasses.replace(
        load_results_config(REPO_ROOT / "configs" / "results.yaml"), synthetic_counts=SMALL_COUNTS
    )


@pytest.fixture(scope="module", autouse=True)
def style(cfg):
    plots.apply_style(cfg)


@pytest.fixture(scope="module")
def session(cfg):
    return loading.open_session(cfg, REPO_ROOT, environ={"E2E_EDA_FORCE_SYNTHETIC": "1"})


@pytest.fixture(scope="module")
def scored(cfg, session):
    return loading.load_scored(cfg, session)


@pytest.fixture(scope="module")
def features(session):
    return analysis.scenario_features(session.index, session.cache_root)


@pytest.fixture(scope="module")
def sizes(session):
    return session.index["cluster"].value_counts().reindex(list(taxonomy.CLUSTERS), fill_value=0)


@pytest.fixture(scope="module")
def bucket_order(sizes):
    return [b for b in sizes.sort_values(ascending=False).index if sizes[b] > 0]


@pytest.fixture(scope="module")
def pair(scored):
    return analysis.paired_frame(scored["champion"], scored["candidate"])


def test_apply_style_sets_the_screen_and_save_resolution(cfg):
    assert mpl.rcParams["figure.dpi"] == cfg.plots.screen_dpi
    assert mpl.rcParams["savefig.dpi"] == cfg.plots.save_dpi
    assert mpl.rcParams["axes.titlelocation"] == "left"


def test_make_tag_labels_synthetic_runs_only():
    assert plots.make_tag(real=True)("Title") == "Title"
    assert plots.make_tag(real=False)("Title") == "[SYNTHETIC] Title"


def test_headline_puts_the_title_through_the_tag_function():
    fig, ax = plt.subplots()

    plots.headline(ax, tag, "Main", "sub")

    assert ax.get_title(loc="left") == PREFIX + "Main"
    plt.close(fig)


def test_bucket_sizes_plot_returns_a_tagged_figure(cfg, sizes):
    fig = plots.bucket_sizes_plot(sizes, ("Intersection", "Cyclists"), 5, cfg, tag)

    assert_tagged_figure(fig)


def test_routing_heatmap_returns_a_tagged_figure(cfg, session):
    counts, pct = analysis.routing_mix(session.index)

    assert_tagged_figure(plots.routing_heatmap(counts, pct, cfg, tag))


def test_ego_speed_plot_returns_a_tagged_figure(cfg, session):
    assert_tagged_figure(plots.ego_speed_plot(session.index, cfg, tag))


def test_future_paths_plot_returns_a_tagged_figure(cfg, features):
    feat, paths = features

    assert_tagged_figure(plots.future_paths_plot(feat, paths, 4.0, 5.0, cfg, tag))


def test_cv_miss_plot_returns_a_tagged_figure(cfg, features):
    feat, _ = features

    assert_tagged_figure(plots.cv_miss_plot(feat, 5.0, cfg, tag))


def test_examples_plot_tags_every_panel_title_and_hides_unused_panels(cfg, features):
    feat, paths = features
    examples = analysis.pick_examples(feat)[:4]

    fig = plots.examples_plot(examples, paths, 4.0, cfg, tag)

    assert sum(ax.axison for ax in fig.axes) == len(examples)
    assert all(t.startswith(PREFIX + "Example ") for t in titles(fig))
    plt.close(fig)


def test_rater_agreement_plot_returns_a_tagged_figure(cfg, features):
    feat, paths = features

    assert_tagged_figure(plots.rater_agreement_plot(feat, analysis.rater_scores(feat, paths), cfg, tag))


def test_rfs_ecdf_plot_returns_a_tagged_figure(cfg, scored):
    assert_tagged_figure(plots.rfs_ecdf_plot(scored, cfg, tag))


def test_rfs_by_bucket_plot_returns_a_tagged_figure(cfg, scored, sizes, bucket_order):
    roles = ["kinematic", "champion", "candidate"]
    labels = {r: cfg.roles[r].label for r in roles}
    cis = analysis.bucket_mean_cis(scored, roles, bucket_order, labels)

    assert_tagged_figure(plots.rfs_by_bucket_plot(cis, bucket_order, sizes, roles, cfg, tag))


def test_score_by_speed_plot_returns_a_tagged_figure(cfg, scored, session):
    labels, table = analysis.speed_quartile_cis(scored, session.index)

    assert_tagged_figure(plots.score_by_speed_plot(labels, table, cfg, tag))


def test_failures_by_bucket_plot_returns_a_tagged_figure(cfg, pair, sizes, bucket_order):
    fail_pct = analysis.failure_rate_by_bucket(pair, bucket_order)

    assert_tagged_figure(plots.failures_by_bucket_plot(fail_pct, sizes, cfg, tag))


def test_failure_transitions_plot_returns_a_tagged_figure(cfg, scored, pair):
    ft = decisions.failure_transition_summary(scored["champion"], scored["candidate"])

    assert_tagged_figure(plots.failure_transitions_plot(ft, analysis.paired_summary(pair), cfg, tag))


def test_paired_difference_plot_returns_a_tagged_figure(cfg, pair):
    assert_tagged_figure(plots.paired_difference_plot(pair, cfg, tag))


def test_width_mde_plot_returns_a_tagged_figure(cfg, scored):
    gate_cfg = gate_config.load_gate_config(REPO_ROOT / "configs" / "gate.yaml")
    gate_cfg = dataclasses.replace(gate_cfg, bootstrap_resamples=200, permutation_mc_draws=200)
    result = decisions.run_gate(scored["champion"], scored["candidate"], gate_cfg, rng_seed=0)
    tested, k = analysis.interval_width_table(result.table)

    assert_tagged_figure(plots.width_mde_plot(tested, k, gate_cfg.delta_rfs, cfg, tag))


def test_false_pass_plot_returns_a_tagged_figure(cfg):
    sim = pd.DataFrame({"n": [5, 30], "false_pass": [0.0, 0.01], "false_fail": [0.02, 0.0]})

    assert_tagged_figure(plots.false_pass_plot(sim, 0.2, 30, cfg, tag))


def test_save_aggregate_writes_a_png(tmp_path, cfg):
    fig, ax = plt.subplots()
    ax.plot([0, 1])

    plots.save_aggregate(fig, tmp_path, "demo", cfg)

    assert (tmp_path / "demo.png").stat().st_size > 0
    plt.close(fig)


def test_every_set_title_in_the_plots_module_goes_through_tag():
    source = (REPO_ROOT / "src" / "e2egate" / "results" / "plots.py").read_text(encoding="utf-8")
    offenders = [ln.strip() for ln in source.splitlines() if ".set_title(" in ln and "tag(" not in ln]

    assert not offenders


def test_plots_module_does_not_import_the_audit_plots_module():
    source = (REPO_ROOT / "src" / "e2egate" / "results" / "plots.py").read_text(encoding="utf-8")

    assert not re.search(r"e2egate\.audit\.plots|from e2egate\.audit import .*plots", source)


def test_gate_forest_plot_title_goes_through_the_tag(cfg):
    table = pd.DataFrame(
        {
            "group": ["Overall", "Cyclists"],
            "n": [100, 0],
            "mean_diff": [-0.1, float("nan")],
            "ci_lo": [-0.2, float("nan")],
            "ci_hi": [0.0, float("nan")],
            "verdict": [decisions.PASS, decisions.NO_TEST],
        }
    )

    fig = plots.gate_forest_plot(table, 0.25, cfg, tag)

    assert_tagged_figure(fig)
