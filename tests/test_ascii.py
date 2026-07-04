"""D8 enforcement: every tracked text file must be pure ASCII.

Math is written in KaTeX ($...$ or $$...$$) whose source is ASCII, so
Greek letters and operators never appear as raw Unicode bytes anywhere
in the repository. See PLAN.md, decision D8.
"""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf",
    ".parquet", ".npz", ".npy", ".pt", ".safetensors",
    ".woff", ".woff2", ".ttf", ".zip", ".gz",
}


def tracked_files():
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    for name in out.stdout.decode("utf-8").split("\0"):
        if name:
            yield REPO_ROOT / name


def test_all_tracked_text_files_are_ascii():
    violations = []
    for path in tracked_files():
        if path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        data = path.read_bytes()
        for lineno, line in enumerate(data.split(b"\n"), start=1):
            for col, byte in enumerate(line, start=1):
                if byte > 0x7F:
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{lineno}:{col} byte 0x{byte:02X}"
                    )
                    break  # one report per line is enough
    assert not violations, (
        "Non-ASCII bytes found (PLAN.md D8: ASCII-only repo; use KaTeX for math):\n"
        + "\n".join(violations[:50])
    )
