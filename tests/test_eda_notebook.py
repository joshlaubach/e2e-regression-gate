"""Executes notebooks/03_eda_and_results.ipynb end to end on its synthetic
fallback, so the notebook cannot silently rot as the library changes.

The fallback is forced with E2E_EDA_FORCE_SYNTHETIC=1, so the test is the
same on a machine that has the real Waymo cache and on one that does not,
and it never reads data/ or writes docs/figures. Besides "every cell runs",
it checks the properties that matter for a notebook that may be committed
with its outputs:

* synthetic data is labelled as such, loudly, in the text and in every
  figure title (the figure titles are checked in the notebook source);
* no scenario identifier appears in any text output (the notebook shows
  aggregates and anonymous examples only; synthetic ids stand in for the
  real ones, which use the same code path);
* nothing is written under docs/figures in synthetic mode.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "03_eda_and_results.ipynb"
FIGURES = REPO_ROOT / "docs" / "figures"

_SYNTHETIC_ID = re.compile(r"synthetic-[a-z0-9_]+-\d{4}")


def _text_outputs(nb) -> list[str]:
    texts: list[str] = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                texts.append(out.text)
            elif out.output_type in ("display_data", "execute_result"):
                for mime in ("text/plain", "text/markdown", "text/html"):
                    if mime in out.data:
                        texts.append(out.data[mime])
    return texts


@pytest.fixture(scope="module")
def executed_notebook():
    before = sorted(p.name for p in FIGURES.glob("*")) if FIGURES.exists() else []
    mp = pytest.MonkeyPatch()
    mp.setenv("E2E_EDA_FORCE_SYNTHETIC", "1")
    mp.setenv("PYTHONPATH", str(REPO_ROOT / "src"))  # the kernel imports e2egate from this checkout
    try:
        nb = nbformat.read(NOTEBOOK, as_version=4)
        NotebookClient(
            nb,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOK.parent)}},
        ).execute()
    finally:
        mp.undo()
    after = sorted(p.name for p in FIGURES.glob("*")) if FIGURES.exists() else []
    return nb, before, after


def test_notebook_runs_top_to_bottom_without_error(executed_notebook):
    nb, _, _ = executed_notebook
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert code_cells
    assert all(c.get("execution_count") for c in code_cells)
    errors = [o for c in code_cells for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors


def test_figures_actually_render(executed_notebook):
    """Importing e2egate.report.plots switches matplotlib to the Agg backend;
    if the notebook's inline backend is lost, every cell still 'runs' but no
    figure is displayed. Count the images the notebook really produced."""
    nb, _, _ = executed_notebook
    n_png = sum(
        "image/png" in out.get("data", {})
        for cell in nb.cells
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
        if out.output_type in ("display_data", "execute_result")
    )
    # 16 figures: bucket sizes, routing heatmap, speed (2 panels), future paths,
    # distance vs speed, six examples, rater agreement, ECDF, per-bucket means,
    # speed quartiles, failures by bucket, failure transitions, paired
    # differences, gate forest plot, width/MDE, false-PASS curve.
    assert n_png >= 16, f"only {n_png} figures rendered, expected 16"


def test_notebook_emits_no_warnings(executed_notebook):
    """Warnings baked into committed outputs look sloppy and often flag a
    soon-to-break API (e.g. a deprecated matplotlib argument)."""
    nb, _, _ = executed_notebook
    stderr = [
        out.text
        for cell in nb.cells
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
        if out.output_type == "stream" and out.name == "stderr"
    ]
    assert not stderr, "\n".join(stderr)[:600]


def test_synthetic_data_is_labelled_in_the_text_output(executed_notebook):
    nb, _, _ = executed_notebook
    joined = "\n".join(_text_outputs(nb))
    assert "SYNTHETIC DATA - NOT WAYMO" in joined
    assert "Findings at a glance (synthetic data)" in joined


def test_every_figure_title_goes_through_the_synthetic_tag(executed_notebook):
    """Titles are built with headline()/tag(); a bare set_title would skip the
    label, so no code cell may call set_title outside the helpers."""
    nb, _, _ = executed_notebook
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        src = cell.source
        if "def headline" in src:
            continue
        for line in src.splitlines():
            if ".set_title(" in line:
                assert "tag(" in line, f"untagged figure title: {line.strip()}"


def test_no_scenario_identifier_appears_in_any_text_output(executed_notebook):
    nb, _, _ = executed_notebook
    leaked = [t for t in _text_outputs(nb) if _SYNTHETIC_ID.search(t)]
    assert not leaked


def test_synthetic_run_writes_nothing_to_docs_figures(executed_notebook):
    _, before, after = executed_notebook
    assert before == after


# --- the notebook exactly as committed (no execution) -----------------------
# The committed copy may carry outputs from a run on the real Waymo cache, so
# its saved text must not contain anything that identifies a record or the
# machine it ran on.

_REAL_SCENARIO_ID = re.compile(r"\b[0-9a-f]{32}-\d+\b")
_LOCAL_PATH = re.compile(r"(?:[A-Za-z]:\\Users\\|/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/)")


def _saved_text() -> str:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    return "\n".join(_text_outputs(nb))


def test_committed_notebook_outputs_contain_no_scenario_ids():
    assert not _REAL_SCENARIO_ID.search(_saved_text())
    assert not _SYNTHETIC_ID.search(_saved_text())


def test_committed_notebook_outputs_contain_no_local_paths():
    assert not _LOCAL_PATH.search(_saved_text())


def test_committed_notebook_outputs_are_not_synthetic_unless_labelled():
    """A committed run is either the real one or visibly synthetic, never an
    unlabelled mixture."""
    text = _saved_text()
    if "SYNTHETIC DATA - NOT WAYMO" in text:
        return  # a synthetic run: labelled, nothing further to check
    assert "Data mode: real." in text or text == ""
