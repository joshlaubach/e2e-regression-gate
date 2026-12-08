"""notebooks/01_data_audit.ipynb: runs on the synthetic fallback, and the committed
copy leaks nothing.

The notebook audits licensed data and this repo is public, so besides "every cell
runs" the tests check the disclosure policy: no scenario identifier or local path in
any saved text, no camera-frame image saved from a ``frames``-tagged cell, and (when
it exists) the findings document carries no identifiers or paths either.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "01_data_audit.ipynb"
RESULTS_NOTEBOOK = REPO_ROOT / "notebooks" / "02_results_and_decision.ipynb"
FINDINGS = REPO_ROOT / "docs" / "data_audit_findings.md"
PLOTS = REPO_ROOT / "src" / "e2egate" / "audit" / "plots.py"
PUBLIC_TEXT_DIRS = ("docs", "archive")
FRAME_LOADERS = ("frame_path", "frame_grid", "surround_view", "load_gray", "read_scenario")

_SYNTHETIC_ID = re.compile(r"synthetic-[a-z0-9_]+-\d{4}")
_REAL_SCENARIO_ID = re.compile(r"\b[0-9a-f]{32}-\d+\b")
_LOCAL_PATH = re.compile(r"(?:[A-Za-z]:\\Users\\|/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/|\\\\wsl)")


# Small counts in sentences: "range 1 to 12 over shards", "3 shards", "from 2 and 40".
_SMALL_COUNT_PROSE = [
    re.compile(r"\b(?:range|from|between)\s+[1-4]\s+(?:to|and)\s+\d+"),
    re.compile(r"(?<![\d.])[1-4]\s+(?:scenarios?|shards?|sequences?|recordings?)\b"),
]


_THRESHOLD_PHRASE = re.compile(r"\bat least [1-4]\b")


def _prose_small_counts(text: str) -> list[str]:
    """Bare counts of 1 to 4 in sentences (table rows are checked separately)."""
    prose = [line for line in text.splitlines() if not line.startswith("|")]
    # "at least N <unit>" states a method threshold (e.g. the ICC's minimum group size), not a count of scenes.
    prose = [_THRESHOLD_PHRASE.sub("at least N", line) for line in prose]
    return [m.group(0) for line in prose for pat in _SMALL_COUNT_PROSE for m in pat.finditer(line)]


def _image_outputs(cell) -> list[str]:
    return [
        mime
        for out in cell.get("outputs", [])
        if out.output_type in ("display_data", "execute_result")
        for mime in out.data
        if mime.startswith("image/")
    ]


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


SCENARIO_LEVEL_PLOTS = ("birds_eye", "future_paths_plot", "examples_plot")
STRIPPED_TAGS = ("frames", "scenario-level")


@pytest.mark.parametrize("path", [NOTEBOOK, RESULTS_NOTEBOOK], ids=lambda p: p.name)
def test_committed_stripped_cells_have_no_outputs(path):
    """Cells tagged `frames` or `scenario-level` are stripped by the pre-commit hook; none may carry outputs."""
    nb = nbformat.read(path, as_version=4)
    tagged = [c for c in nb.cells if set(c.metadata.get("tags", [])) & set(STRIPPED_TAGS)]
    assert tagged, "expected at least one stripped-tag cell"
    assert all(not c.outputs and c.execution_count is None for c in tagged)


@pytest.mark.parametrize("path", [NOTEBOOK, RESULTS_NOTEBOOK], ids=lambda p: p.name)
def test_cells_drawing_scenario_level_figures_carry_the_scenario_level_tag(path):
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code" and any(re.search(rf"plots\.{n}\(", cell.source) for n in SCENARIO_LEVEL_PLOTS):
            assert "scenario-level" in cell.metadata.get("tags", []), cell.source[:80]


def test_results_notebook_has_no_committed_jpeg_output():
    nb = nbformat.read(RESULTS_NOTEBOOK, as_version=4)
    assert not [c.source[:60] for c in nb.cells if c.cell_type == "code" and "image/jpeg" in _image_outputs(c)]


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


def test_no_committed_output_is_a_jpeg():
    """Camera frames are JPEGs; matplotlib figures are PNGs. A jpeg output is a frame."""
    jpegs = [
        c.source[:60] for c in _committed_nb().cells if c.cell_type == "code" and "image/jpeg" in _image_outputs(c)
    ]
    assert not jpegs, jpegs


def test_no_committed_image_output_in_a_cell_that_loads_frames():
    """Even without the `frames` tag, a cell that calls a frame loader must not keep an image."""
    bad = [
        c.source[:60]
        for c in _committed_nb().cells
        if c.cell_type == "code" and _image_outputs(c) and any(name in c.source for name in FRAME_LOADERS)
    ]
    assert not bad, bad


def test_the_output_scan_catches_a_jpeg_and_an_image_in_a_frame_loading_cell():
    nb = nbformat.v4.new_notebook()
    cell = nbformat.v4.new_code_cell("plots.frame_grid(...)")
    cell.outputs = [nbformat.v4.new_output("display_data", data={"image/jpeg": "x", "text/plain": "y"})]
    nb.cells.append(cell)
    assert _image_outputs(nb.cells[0]) == ["image/jpeg"]
    assert any(name in nb.cells[0].source for name in FRAME_LOADERS)


def _public_text_files() -> list[Path]:
    return sorted(p for d in PUBLIC_TEXT_DIRS for p in (REPO_ROOT / d).rglob("*.md"))


def test_docs_and_archive_hold_no_ids_or_local_paths():
    files = _public_text_files()
    assert files, "expected markdown under docs/ and archive/"
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not _REAL_SCENARIO_ID.search(text), path.name
        assert not _SYNTHETIC_ID.search(text), path.name
        assert not _LOCAL_PATH.search(text), path.name


def test_prose_scan_finds_small_counts_and_ignores_big_ones():
    assert _prose_small_counts("median 5, range 1 to 12 over 93 shards.")
    assert _prose_small_counts("only 3 shards held it")
    assert not _prose_small_counts("median 5, range <5 to 12 over 93 shards, 2000 times, 3 raters.")
    assert not _prose_small_counts("| range 1 to 12 | 2 shards |")  # table rows have their own check
    assert not _prose_small_counts("over shards with at least 2 scenarios (intraclass correlation)")
    assert _prose_small_counts("at least 2 scenarios, and only 3 shards held it")  # a real count still caught


def test_committed_findings_doc_has_no_bare_small_counts_in_prose():
    if not FINDINGS.exists():
        pytest.skip("findings doc not generated yet (needs a run on the real cache)")
    assert not _prose_small_counts(FINDINGS.read_text(encoding="ascii"))


# --- the pre-commit hook ------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def _notebook_json(frame_png: bool) -> str:
    nb = nbformat.v4.new_notebook()
    cell = nbformat.v4.new_code_cell("plots.frame_grid()")
    cell.metadata["tags"] = ["frames"]
    if frame_png:
        cell.outputs = [nbformat.v4.new_output("display_data", data={"image/png": "AAAA"})]
    nb.cells.append(cell)
    return nbformat.writes(nb)


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
@pytest.mark.parametrize("name", ["plain.ipynb", "with space.ipynb"])
def test_pre_commit_hook_strips_frames_from_staged_notebooks_even_with_spaces_in_the_name(tmp_path, name):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo, "init", "-q")
    for script in ("pre-commit", "strip_frame_outputs.py"):
        shutil.copy(REPO_ROOT / "scripts" / script, repo / "scripts" / script)
    (repo / name).write_text(_notebook_json(frame_png=True), encoding="utf-8")
    _git(repo, "add", "--", name)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    subprocess.run(["bash", "scripts/pre-commit"], cwd=repo, check=True, env=env, capture_output=True)
    staged = _git(repo, "show", f":{name}")
    assert "image/png" not in staged


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_pre_commit_hook_also_covers_copied_notebooks():
    hook = (REPO_ROOT / "scripts" / "pre-commit").read_text(encoding="utf-8")
    assert "--diff-filter=ACMR" in hook and "-z" in hook


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_pre_commit_hook_refuses_a_partially_staged_notebook(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    _git(repo, "init", "-q")
    for script in ("pre-commit", "strip_frame_outputs.py"):
        shutil.copy(REPO_ROOT / "scripts" / script, repo / "scripts" / script)
    notebook = repo / "nb.ipynb"
    notebook.write_text(_notebook_json(frame_png=False), encoding="utf-8")
    _git(repo, "add", "--", "nb.ipynb")
    staged_before = _git(repo, "show", ":nb.ipynb")
    notebook.write_text(_notebook_json(frame_png=True), encoding="utf-8")  # changed after staging
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}

    done = subprocess.run(["bash", "scripts/pre-commit"], cwd=repo, env=env, capture_output=True, text=True)

    assert done.returncode != 0 and "unstaged changes" in done.stderr
    assert _git(repo, "show", ":nb.ipynb") == staged_before
