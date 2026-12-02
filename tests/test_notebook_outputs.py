"""The baseline-diff tool every behaviour-preserving step uses (scripts/dev/notebook_outputs.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "notebook_outputs", REPO_ROOT / "scripts" / "dev" / "notebook_outputs.py"
)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def _row(cell, kind, text=None, sha=None):
    row = {"cell": cell, "kind": kind}
    row.update({"text": text} if sha is None else {"sha256": sha})
    return row


def test_identical_dumps_have_no_differences():
    rows = [_row(1, "text/markdown", "hello"), _row(2, "png", sha="abc")]
    assert tool.compare(rows, [dict(r) for r in rows]) == []


def test_wall_clock_timings_are_masked():
    before = [_row(6, "text/markdown", "read in 0.2 s (0.3 ms per scenario); a full read including 8 JPEGs takes 7 ms")]
    after = [_row(6, "text/markdown", "read in 1.4 s (2.9 ms per scenario); a full read including 8 JPEGs takes 51 ms")]
    assert tool.compare(before, after) == []


def test_temporary_paths_are_masked():
    before = [_row(2, "stream", "cache at /tmp/e2egate_audit_ab12cd/cache")]
    after = [_row(2, "stream", "cache at /tmp/e2egate_audit_zz99yy/cache")]
    assert tool.compare(before, after) == []


def test_any_other_text_change_is_reported():
    before = [_row(8, "text/markdown", "14 of 17 checks found nothing")]
    after = [_row(8, "text/markdown", "13 of 17 checks found nothing")]
    (problem,) = tool.compare(before, after)
    assert "cell 8" in problem


def test_figure_and_structure_changes_are_reported():
    assert tool.compare([_row(3, "png", sha="a")], [_row(3, "png", sha="b")])
    assert tool.compare([_row(3, "png", sha="a")], [])
    assert tool.compare([_row(3, "png", sha="a")], [_row(4, "png", sha="a")])


def test_outputs_of_reads_text_and_hashes_images(tmp_path):
    nb = nbformat.v4.new_notebook()
    cell = nbformat.v4.new_code_cell("x")
    cell.outputs = [
        nbformat.v4.new_output("stream", name="stdout", text="hi\n"),
        nbformat.v4.new_output("display_data", data={"text/plain": "<Figure>", "image/png": "aGVsbG8="}),
    ]
    nb.cells = [nbformat.v4.new_markdown_cell("# t"), cell]
    rows = tool.outputs_of(nb)
    assert rows[0] == {"cell": 1, "kind": "stdout", "text": "hi\n"}
    assert {r["kind"] for r in rows[1:]} == {"text/plain", "png"}
    assert len(next(r for r in rows if r["kind"] == "png")["sha256"]) == 64


def test_dump_executes_a_notebook_and_writes_json(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("import os\nprint(os.environ['E2E_EDA_FORCE_SYNTHETIC'])")]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = tmp_path / "n.ipynb"
    nbformat.write(nb, path)
    out = tmp_path / "out.json"
    tool.dump(path, out)
    assert json.loads(out.read_text()) == [{"cell": 0, "kind": "stdout", "text": "1\n"}]


def test_format_order_inside_one_output_does_not_matter():
    """A saved notebook stores an output's formats sorted; a freshly executed one keeps the
    kernel's order. The same notebook must compare identical either way."""
    data = {"text/plain": "<IPython.core.display.Markdown object>", "text/markdown": "**hi**"}

    def nb_with(order):
        nb = nbformat.v4.new_notebook()
        cell = nbformat.v4.new_code_cell("x")
        cell.outputs = [nbformat.v4.new_output("display_data", data={k: data[k] for k in order})]
        nb.cells = [cell]
        return nb

    kernel_order = tool.outputs_of(nb_with(["text/plain", "text/markdown"]))
    saved_order = tool.outputs_of(nb_with(["text/markdown", "text/plain"]))
    assert tool.compare(kernel_order, saved_order) == []
