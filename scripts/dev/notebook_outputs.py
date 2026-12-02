"""Record and compare a notebook's outputs, to prove a refactor changed no behaviour.

    python scripts/dev/notebook_outputs.py dump NOTEBOOK.ipynb OUT.json
    python scripts/dev/notebook_outputs.py compare BEFORE.json AFTER.json

``dump`` executes the notebook in a fresh kernel on the synthetic fallback
(E2E_EDA_FORCE_SYNTHETIC=1, this checkout's src/ on PYTHONPATH) and records every
output in cell order: stream text and text/plain, text/markdown, text/html verbatim,
images as sha256. ``compare`` reports every difference except the named volatile
patterns below; it exits 1 when anything differs. Keep the JSON files outside the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXT_MIMES = ("text/plain", "text/markdown", "text/html")
EXECUTION_TIMEOUT_S = 1800

# Volatile output that changes between identical runs. Add a pattern only with a reason.
VOLATILE_PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
    # wall-clock timings in the audit notebook's loading note
    "load_timing": (re.compile(r"read in [\d.]+ s \([\d.]+ ms per scenario\)"), "read in T s (T ms per scenario)"),
    "full_read_timing": (re.compile(r"takes \d+ ms"), "takes T ms"),
    # tempfile.mkdtemp directories (Windows and POSIX)
    "temp_dir": (re.compile(r"[\w:\\/.-]*e2egate_\w+_[A-Za-z0-9_]{6,}"), "<TMP>"),
}


def mask(text: str) -> str:
    """Replace every volatile pattern with its stable placeholder."""
    for pattern, placeholder in VOLATILE_PATTERNS.values():
        text = pattern.sub(placeholder, text)
    return text


def outputs_of(nb: nbformat.NotebookNode) -> list[dict]:
    """Every code-cell output in order, as {cell, kind, text} or {cell, kind, sha256}."""
    rows: list[dict] = []
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                rows.append({"cell": index, "kind": out.name, "text": out.text})
            elif out.output_type in ("display_data", "execute_result"):
                for mime, value in sorted(out.data.items()):  # saved notebooks store formats sorted
                    if mime.startswith("image/"):
                        digest = hashlib.sha256(value.encode()).hexdigest()
                        rows.append({"cell": index, "kind": mime.split("/")[1], "sha256": digest})
                    elif mime in TEXT_MIMES:
                        rows.append({"cell": index, "kind": mime, "text": value})
            elif out.output_type == "error":
                rows.append({"cell": index, "kind": "error", "text": f"{out.ename}: {out.evalue}"})
    return rows


def dump(notebook: Path, out_path: Path) -> list[dict]:
    """Execute ``notebook`` on the synthetic fallback and write its outputs to ``out_path``."""
    nb = nbformat.read(notebook, as_version=4)
    saved = {k: os.environ.get(k) for k in ("E2E_EDA_FORCE_SYNTHETIC", "PYTHONPATH")}
    os.environ["E2E_EDA_FORCE_SYNTHETIC"] = "1"
    os.environ["PYTHONPATH"] = str(REPO_ROOT / "src")
    try:
        client = NotebookClient(
            nb,
            timeout=EXECUTION_TIMEOUT_S,
            kernel_name="python3",
            resources={"metadata": {"path": str(Path(notebook).resolve().parent)}},
        )
        client.execute()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    rows = outputs_of(nb)
    Path(out_path).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def compare(before: list[dict], after: list[dict]) -> list[str]:
    """Human-readable differences after masking volatile patterns (empty list = identical)."""
    problems: list[str] = []
    if len(before) != len(after):
        problems.append(f"output count differs: {len(before)} before, {len(after)} after")
    for i, (a, b) in enumerate(zip(before, after, strict=False)):
        where = f"output {i} (cell {a['cell']}, {a['kind']})"
        if (a["cell"], a["kind"]) != (b["cell"], b["kind"]):
            problems.append(f"{where}: became cell {b['cell']}, {b['kind']}")
        elif "sha256" in a:
            if a["sha256"] != b.get("sha256"):
                problems.append(f"{where}: image differs")
        elif mask(a["text"]) != mask(b.get("text", "")):
            problems.append(
                f"{where}: text differs\n  before: {mask(a['text'])[:300]}\n  after:  {mask(b['text'])[:300]}"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dump")
    d.add_argument("notebook", type=Path)
    d.add_argument("out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    args = parser.parse_args(argv)
    if args.command == "dump":
        rows = dump(args.notebook, args.out)
        print(f"{len(rows)} outputs written to {args.out}")
        return 0
    problems = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    for problem in problems:
        print(problem)
    print("IDENTICAL" if not problems else f"{len(problems)} difference(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
