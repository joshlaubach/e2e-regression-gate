"""Remove the outputs of `frames`- and `scenario-level`-tagged notebook cells in place.

The Waymo license forbids redistributing frames (camera images), and scenario-level
trajectory figures are stripped because permission to redistribute them has not been
established. This repo is public, so the pre-commit hook (scripts/pre-commit, installed
with `make install-hooks`) runs this on every staged notebook. Usage: python scripts/strip_frame_outputs.py notebooks/x.ipynb ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e2egate.data.disclosure import clear_frame_outputs  # noqa: E402


def main(paths: list[str]) -> int:
    for name in paths:
        path = Path(name)
        nb = json.loads(path.read_text(encoding="utf-8"))
        cleaned = clear_frame_outputs(nb)
        if cleaned != nb:
            path.write_text(json.dumps(cleaned, indent=1, ensure_ascii=True) + "\n", encoding="ascii")
            print(f"stripped frame outputs: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
