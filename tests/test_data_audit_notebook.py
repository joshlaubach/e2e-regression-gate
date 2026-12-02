"""notebooks/01_data_audit.ipynb: runs on the synthetic fallback, and the committed
copy leaks nothing.

The notebook audits licensed data and this repo is public, so besides "every cell
runs" the tests check the disclosure policy: no scenario identifier or local path in
any saved text, no camera-frame image saved from a ``frames``-tagged cell, and (when
it exists) the findings document carries no identifiers or paths either.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "01_data_audit.ipynb"
FINDINGS = REPO_ROOT / "docs" / "data_audit_findings.md"
PLOTS = REPO_ROOT / "src" / "e2egate" / "audit" / "plots.py"

_SYNTHETIC_ID = re.compile(r"synthetic-[a-z0-9_]+-\d{4}")
_REAL_SCENARIO_ID = re.compile(r"\b[0-9a-f]{32}-\d+\b")
_LOCAL_PATH = re.compile(r"(?:[A-Za-z]:\\Users\\|/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/|\\\\wsl)")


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
            elif out.output_type == "error":
                texts.append("\n".join(out.traceback) + out.ename + out.evalue)
    return texts


def _all_text(nb) -> str:
    """Saved outputs plus every markdown cell's source."""
    md = [c.source for c in nb.cells if c.cell_type == "markdown"]
    return "\n".join(_text_outputs(nb) + md)


@pytest.fixture(scope="module")
def executed_notebook():
    mp = pytest.MonkeyPatch()
    mp.setenv("E2E_EDA_FORCE_SYNTHETIC", "1")
    mp.setenv("PYTHONPATH", str(REPO_ROOT / "src"))  # the notebook imports e2egate; no sys.path edits in it
    findings_before = FINDINGS.read_bytes() if FINDINGS.exists() else None
    try:
        nb = nbformat.read(NOTEBOOK, as_version=4)
        NotebookClient(
            nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK.parent)}}
        ).execute()
    finally:
        mp.undo()
    findings_after = FINDINGS.read_bytes() if FINDINGS.exists() else None
    return nb, findings_before, findings_after


def test_runs_top_to_bottom_without_error(executed_notebook):
    nb, _, _ = executed_notebook
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.get("execution_count") for c in code_cells)
    assert not [o for c in code_cells for o in c.outputs if o.output_type == "error"]


def test_no_stderr_warnings(executed_notebook):
    nb, _, _ = executed_notebook
    stderr = [
        o.text
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
        if o.output_type == "stream" and o.name == "stderr"
    ]
    assert not stderr, "\n".join(stderr)[:600]


def test_synthetic_run_is_labelled(executed_notebook):
    nb, _, _ = executed_notebook
    assert "SYNTHETIC DATA - NOT WAYMO" in "\n".join(_text_outputs(nb))


def test_run_leaks_no_ids_or_paths(executed_notebook):
    nb, _, _ = executed_notebook
    joined = "\n".join(_text_outputs(nb))
    assert not _SYNTHETIC_ID.search(joined)
    assert not _REAL_SCENARIO_ID.search(joined)
    assert not _LOCAL_PATH.search(joined)


def test_synthetic_run_does_not_write_the_findings_doc(executed_notebook):
    _, before, after = executed_notebook
    assert before == after


def _plot_functions() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(PLOTS.read_text(encoding="utf-8"))
    return {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}


def _calls(func: ast.FunctionDef, attr: str) -> list[ast.Call]:
    return [
        c
        for c in ast.walk(func)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == attr
    ]


def test_every_figure_title_goes_through_the_synthetic_tag():
    """Titles are built with tag(); a bare title would hide that a figure is synthetic. A tagged
    suptitle labels the whole figure, so its panel titles need no tag."""
    source = PLOTS.read_text(encoding="utf-8")
    for name, func in _plot_functions().items():
        suptitles = _calls(func, "suptitle")
        figure_tagged = any("tag(" in ast.get_source_segment(source, c) for c in suptitles)
        for call in suptitles + ([] if figure_tagged else _calls(func, "set_title")):
            assert "tag(" in ast.get_source_segment(source, call), f"untagged title in plots.{name}"


# --- the notebook and doc exactly as committed (no execution) ---------------


def _committed_nb():
    return nbformat.read(NOTEBOOK, as_version=4)


def test_committed_notebook_has_no_ids_or_paths():
    joined = _all_text(_committed_nb())
    assert not _SYNTHETIC_ID.search(joined)
    assert not _REAL_SCENARIO_ID.search(joined)
    assert not _LOCAL_PATH.search(joined)


def test_committed_frame_cells_have_no_outputs():
    """Cells tagged `frames` draw camera images; their outputs must not be committed
    (Waymo license: no redistribution of frames). See scripts/strip_frame_outputs.py."""
    frame_cells = [c for c in _committed_nb().cells if "frames" in c.metadata.get("tags", [])]
    assert frame_cells, "expected at least one frames-tagged cell"
    assert all(not c.outputs for c in frame_cells)


def test_only_frames_tagged_cells_draw_images():
    """A plots function that calls imshow draws camera frames; notebook cells calling one must
    carry the `frames` tag so the hook strips their outputs (a new untagged call cannot slip
    frames into a commit), and no notebook cell may call imshow itself."""
    drawing = {name for name, f in _plot_functions().items() if _calls(f, "imshow")}
    assert drawing, "expected at least one frame-drawing function in plots.py"
    for cell in _committed_nb().cells:
        if cell.cell_type != "code":
            continue
        assert "imshow(" not in cell.source, "notebook cells must not draw frames directly"
        if any(re.search(rf"plots\.{name}\(", cell.source) for name in drawing):
            assert "frames" in cell.metadata.get("tags", []), cell.source[:80]


def test_notebook_does_not_edit_sys_path():
    assert not any("sys.path" in c.source for c in _committed_nb().cells if c.cell_type == "code")


def test_committed_findings_doc_has_no_bare_small_counts_in_tables():
    """A table cell that is exactly 1 to 4 is an unsuppressed small count."""
    if not FINDINGS.exists():
        pytest.skip("findings doc not generated yet (needs a run on the real cache)")
    bad = []
    for line in FINDINGS.read_text(encoding="ascii").splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            bad += [c.strip() for c in line.strip("|").split("|") if re.fullmatch(r"[1-4]", c.strip())]
    assert not bad, f"unsuppressed small counts in tables: {bad}"


def test_committed_findings_doc_has_no_ids_or_paths():
    if not FINDINGS.exists():
        pytest.skip("findings doc not generated yet (needs a run on the real cache)")
    text = FINDINGS.read_text(encoding="ascii")
    assert not _REAL_SCENARIO_ID.search(text)
    assert not _SYNTHETIC_ID.search(text)
    assert not _LOCAL_PATH.search(text)
