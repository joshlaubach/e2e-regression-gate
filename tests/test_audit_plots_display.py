"""Figures and the notebook report (src/e2egate/audit/plots.py, display.py)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from e2egate.audit import display, images, mining, plots
from e2egate.data import disclosure

SYN = lambda title: f"[SYNTHETIC] {title}"  # noqa: E731


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _titles(*figs: Figure) -> list[str]:
    out = []
    for fig in figs:
        if fig._suptitle is not None:
            out.append(fig._suptitle.get_text())
        out += [t for ax in fig.axes for loc in ("left", "center", "right") if (t := ax.get_title(loc=loc))]
    return out


@pytest.fixture
def no_show(monkeypatch):
    """Fail if a plot function shows or closes a figure; both belong to the caller."""

    def _forbidden(*args, **kwargs):
        raise AssertionError("plot functions must neither show nor close figures")

    with monkeypatch.context() as patch:
        patch.setattr(plt, "show", _forbidden)
        patch.setattr(plt, "close", _forbidden)
        yield


def test_style_is_applied(audit_cfg):
    plots.apply_style(audit_cfg.plots)
    assert plt.rcParams["axes.grid"] is True
    assert plt.rcParams["figure.dpi"] == audit_cfg.plots.dpi


def test_histogram_row_drops_nan_and_tags_every_title(audit_cfg):
    values = np.array([1.0, 2.0, np.nan, 3.0])
    fig = plots.histogram_row([(values, "a", "x"), (values, "b", "x")], 5, SYN, audit_cfg.plots, log_y=True)
    assert _titles(fig) == ["[SYNTHETIC] a", "[SYNTHETIC] b"]
    assert fig.axes[0].get_yscale() == "log"
    plt.close(fig)


def test_birds_eye_draws_every_scenario_and_the_examples(audit_arrays, audit_cfg, no_show):
    picks = [("random", i) for i in range(4)]
    fig = plots.birds_eye(audit_arrays, picks, 4, SYN, audit_cfg.plots)
    left, right = fig.axes
    assert len(left.lines) == audit_arrays.n
    assert [t.get_text() for t in right.texts] == list("ABCD")
    assert len(_titles(fig)) == 2 and all(t.startswith("[SYNTHETIC]") for t in _titles(fig))


def test_brightness_and_interval_and_pca_figures_are_tagged(audit_cfg, audit_session, no_show):
    brightness = pd.DataFrame({"FRONT": [10.0, 200.0], "REAR": [50.0, 60.0]})
    brightness_fig = plots.brightness_by_camera(brightness, "FRONT", SYN, audit_cfg.plots)
    interval_fig = plots.interval_plot(
        pd.DataFrame({"mean speed (m/s)": [4.0], "ci_low": [3.0], "ci_high": [5.0]}, index=["Cyclists"]),
        SYN,
        audit_cfg.plots,
    )
    space = mining.build_feature_space(np.random.default_rng(0).normal(size=(40, 9)), audit_cfg.mining)
    pca_fig = plots.pca_scatter(space, audit_session.index["cluster"], SYN, audit_cfg.plots)
    for fig in (brightness_fig, interval_fig, pca_fig):
        assert _titles(fig) and all(t.startswith("[SYNTHETIC]") for t in _titles(fig))


def test_pca_scatter_marks_no_outliers(audit_cfg, audit_session):
    space = mining.build_feature_space(np.random.default_rng(0).normal(size=(40, 9)), audit_cfg.mining)
    fig = plots.pca_scatter(space, audit_session.index["cluster"], SYN, audit_cfg.plots)
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert not any("outlier" in label for label in labels)


def test_frame_plots_draw_images_and_tag_the_figure(audit_session, audit_cfg, no_show):
    ids = list(audit_session.index["scenario_id"])
    speed0 = np.arange(len(ids), dtype=float)
    picks = [(f"p{i}", i) for i in range(8)]
    grid = plots.frame_grid(picks, "FRONT", audit_session.cache_root, ids, audit_session.index["cluster"], speed0, SYN)
    assert len(grid.axes[0].images) == 1
    assert _titles(grid)[0] == "[SYNTHETIC] 4.1 FRONT camera, 4 random and 4 extreme scenarios"
    surround = plots.surround_view(0, audit_cfg.cameras, audit_session.cache_root, ids, SYN)
    assert sum(len(ax.images) for ax in surround.axes) == 8
    assert images.frame_path(audit_session.cache_root, ids[0], "FRONT").exists()


# --- report -----------------------------------------------------------------


def test_tag_prefixes_only_synthetic_runs(tmp_path):
    assert display.AuditReport(real=False, raw_dir=None).tag("t") == "[SYNTHETIC] t"
    assert display.AuditReport(real=True, raw_dir=tmp_path).tag("t") == "t"


def test_show_writes_the_true_table_and_keeps_the_suppressed_one(tmp_path):
    report = display.AuditReport(real=True, raw_dir=tmp_path / "raw")
    report.show(pd.DataFrame({"x": [1, 50]}, index=["rare", "common"]), "tbl", "6", "counts", "Title")
    assert pd.read_csv(tmp_path / "raw" / "tbl.csv", index_col=0).loc["rare", "x"] == 1
    assert report.tables[0][2].loc["rare", "x"] == "<5"


def test_synthetic_report_writes_no_raw_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = display.AuditReport(real=False, raw_dir=None)
    report.show(pd.DataFrame({"x": [1]}), "tbl", "6")
    report.write_findings(tmp_path / "findings.md", "findings.md")
    assert not list(tmp_path.iterdir())


def test_findings_are_ordered_by_section_number_and_stated_thresholds_match_disclosure(tmp_path):
    report = display.AuditReport(real=True, raw_dir=None)
    report.note("10", "ten")
    report.note("2", "two")
    report.record("12", "twelve")
    report.table(pd.DataFrame({"a": [1]}), "2", "A table")
    text = report.findings_markdown()
    assert text.index("## Section 2") < text.index("## Section 10") < text.index("## Section 12")
    assert "| a |" in text and "**A table**" in text
    assert f"n >= {disclosure.MIN_STAT}" in text and f"n >= {disclosure.MIN_EXTREME}" in text


def test_write_findings_writes_ascii_and_replaces_other_characters(tmp_path):
    report = display.AuditReport(real=True, raw_dir=None)
    report.note("2", "caf\u00e9")
    target = tmp_path / "findings.md"
    report.write_findings(target, "findings.md")
    assert target.read_bytes().isascii() and "caf?" in target.read_text(encoding="ascii")


def test_markdown_table_keeps_integers_as_integers():
    table = display.markdown_table(pd.DataFrame({"files": [3832], "size": [1.5]}, index=pd.Index(["jpg"], name="ext")))
    assert "| jpg | 3832 | 1.5 |" in table and table.startswith("| ext | files | size |")


def test_footnote_names_the_configured_raw_folder_not_a_local_path(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(display, "display", lambda obj: shown.append(obj))
    report = display.AuditReport(real=True, raw_dir=tmp_path / "raw", raw_dir_label="somewhere/else")
    report.show(pd.DataFrame({"x": [50]}), "tbl", "6")
    footnote = str(shown[-1].data)
    assert "somewhere/else/tbl.csv" in footnote
    assert str(tmp_path) not in footnote


def test_frame_grid_needs_exactly_as_many_picks_as_panels(audit_session):
    ids = list(audit_session.index["scenario_id"])
    picks = [(f"p{i}", i) for i in range(7)]
    with pytest.raises(ValueError):
        plots.frame_grid(
            picks, "FRONT", audit_session.cache_root, ids, audit_session.index["cluster"], np.zeros(len(ids)), SYN
        )
