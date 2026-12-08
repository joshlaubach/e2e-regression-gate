"""Small-cell suppression for tables shown in the data-audit notebook.

The Waymo data is licensed and this repo is public. A count of 1 to 4 scenarios
nearly names a scene, so anything shown is suppressed below a threshold while
the true table is written to a gitignored folder (``shown``).

Rules: counts of 1 to 4 show as "<5" (0 is shown: an empty cell points at no
scene); group statistics need n >= MIN_STAT; min/max need n >= MIN_EXTREME.
In tables with totals, further cells are withheld until no chain of row, column
and Total sums recovers a sum under 5, and solving all of them together cannot
pin any "<5" cell to one value. A reader may still narrow a cell (two "<5" cells
under a total of 7 are each 3 or 4); totals are published, so that is inherent.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

MIN_COUNT = 5
MIN_STAT = 5
MIN_EXTREME = 20
_TOTAL_LABELS = ("Total", "All")
HIDDEN = f"<{MIN_COUNT}"
HIDDEN_EXTREME = f"<{MIN_EXTREME}"
NEARLY_ALL = "nearly all"  # a share whose complement is under MIN_COUNT
WITHHELD = "withheld"  # hidden only so a hidden neighbour cannot be recovered; the value itself may be large


class SuppressionError(RuntimeError):
    """Raised when no further withholding can stop a small sum being recovered."""


def _is_hidden(out: pd.DataFrame, cell: tuple) -> bool:
    return out.loc[cell] in (HIDDEN, WITHHELD)


def _protect_line(out: pd.DataFrame, df: pd.DataFrame, cells: list, total: float) -> None:
    """Keep the hidden cells of one row/column from being recovered by subtracting the
    shown ones from the shown total: while that recoverable sum is below MIN_COUNT, also
    hide the smallest shown non-zero cell on the line (hiding a 0 changes nothing)."""
    while True:
        hidden = [c for c in cells if _is_hidden(out, c)]
        shown_cells = [c for c in cells if not _is_hidden(out, c)]
        candidates = [c for c in shown_cells if df.loc[c] > 0]
        if not hidden or not candidates:
            return
        if total - sum(df.loc[c] for c in shown_cells) >= MIN_COUNT:
            return
        out.loc[min(candidates, key=lambda c: df.loc[c])] = WITHHELD


def _lines(df: pd.DataFrame, total_row, total_col) -> list[tuple[list, tuple]]:
    """Every additive constraint a reader can use: (cells, total cell), including the
    Total column summing to the grand total and the Total row likewise."""
    rows = [r for r in df.index if r != total_row]
    cols = [c for c in df.columns if c != total_col]
    lines = []
    if total_col is not None:
        lines += [([(r, c) for c in cols], (r, total_col)) for r in df.index]
    if total_row is not None:
        lines += [([(r, c) for r in rows], (total_row, c)) for c in df.columns]
    return lines


def _leaking_line(out: pd.DataFrame, df: pd.DataFrame, lines: list) -> tuple[list, tuple] | None:
    """Play the reader: fill in any line with exactly one unknown, repeatedly; return a
    line that gives away a value of 1 to MIN_COUNT - 1 (one filled-in cell, or the sum of
    the unknown cells under a known total)."""
    known = {(r, c) for r in df.index for c in df.columns if not _is_hidden(out, (r, c))}
    while True:
        for cells, total in lines:
            unknown_sum = sum(df.loc[c] for c in cells if c not in known)
            if total in known and 0 < unknown_sum < MIN_COUNT:
                return cells, total
        filled = []
        for cells, total in lines:
            unknown = [e for e in (*cells, total) if e not in known]
            if len(unknown) == 1:
                if 0 < df.loc[unknown[0]] < MIN_COUNT:
                    return cells, total
                filled.append(unknown[0])
        if not filled:
            return None
        known.update(filled)


def _pinned_cell(out: pd.DataFrame, df: pd.DataFrame, lines: list) -> tuple | None:
    """Solve all published constraints at once; return a "<5" cell that can take only one
    value, else None.

    The reader knows every shown value, every row/column/Total sum, that counts are whole
    numbers, that "<5" means 1 to 4 and that "withheld" means 0 or at least MIN_COUNT.
    Solving the system jointly (integer programs) catches deductions that combine several
    marginals, which no line-by-line check can see.
    """
    cells = [(r, c) for r in df.index for c in df.columns]
    small = [cell for cell in cells if out.loc[cell] == HIDDEN]
    if not small or not lines:
        return None
    withheld = [cell for cell in cells if out.loc[cell] == WITHHELD]
    index = {cell: i for i, cell in enumerate(small + withheld)}
    n, m = len(index), len(withheld)
    big = float(df.to_numpy().sum()) + MIN_COUNT
    matrix, low, high = [], [], []
    for parts, total in lines:
        row, rhs = np.zeros(n + m), 0.0
        for cell, sign in [*((c, 1) for c in parts), (total, -1)]:
            if cell in index:
                row[index[cell]] += sign
            else:
                rhs -= sign * df.loc[cell]
        matrix.append(row)
        low.append(rhs)
        high.append(rhs)
    for j, cell in enumerate(withheld):  # z = 0 forces the value to 0, z = 1 to >= MIN_COUNT
        for factor, lo, hi in ((MIN_COUNT, 0.0, np.inf), (big, -np.inf, 0.0)):
            row = np.zeros(n + m)
            row[index[cell]], row[n + j] = 1, -factor
            matrix.append(row)
            low.append(lo)
            high.append(hi)
    constraints = LinearConstraint(np.array(matrix), low, high)
    bounds = Bounds([1] * len(small) + [0] * (len(withheld) + m), [MIN_COUNT - 1] * len(small) + [big] * m + [1] * m)

    def solve(cell: tuple, sign: int) -> np.ndarray:
        objective = np.zeros(n + m)
        objective[index[cell]] = sign
        res = milp(objective, constraints=constraints, integrality=np.ones(n + m), bounds=bounds)
        if not res.success:
            raise SuppressionError(f"could not verify the table is safe to publish: {res.message}")
        return np.rint(res.x).astype(int)

    seen: dict = {cell: set() for cell in small}
    for cell in small:
        for sign in (1, -1):
            if len(seen[cell]) > 1:
                break
            solution = solve(cell, sign)
            for other in small:  # one solution is also a witness for every other cell
                seen[other].add(solution[index[other]])
        if len(seen[cell]) == 1:
            return cell
    return None


def _close_leaks(out: pd.DataFrame, df: pd.DataFrame, total_row, total_col) -> None:
    """Withhold more cells until no small sum can be recovered through any chain of lines
    and no "<5" cell can be solved to a single value from all the marginals together.

    Picks the smallest shown non-zero cell on the leaking line; else on a line that shares
    a cell with it (a value was rebuilt from there); else anywhere; a shown 0 only as a
    last resort (it can matter when it lets a reader rebuild a neighbour). Totals are
    never withheld: the same marginals (bucket sizes) are printed in other tables, so
    hiding one protects nothing. A leak only a total could close raises SuppressionError:
    merge the small rows instead.
    """
    lines = _lines(df, total_row, total_col)
    inner = [(r, c) for r in df.index for c in df.columns if r != total_row and c != total_col]
    while True:
        leak = _leaking_line(out, df, lines)
        if leak is None:  # cheap checks pass; now the joint solve
            pinned = _pinned_cell(out, df, lines)
            if pinned is None:
                return
            leak = ([], pinned)
        cells, total = leak
        touching = sorted({e for cs, t in lines if {*cs, t} & {*cells, total} for e in cs}, key=str)
        pools = [(cells, False), (touching, False), (inner, False), (touching, True), (inner, True)]
        for pool, zeros in pools:
            candidates = [c for c in pool if c in inner and not _is_hidden(out, c) and (zeros or df.loc[c] > 0)]
            if candidates:
                out.loc[min(candidates, key=lambda c: df.loc[c])] = WITHHELD
                break
        else:
            raise SuppressionError("a small count stays recoverable; this table cannot be published")


def suppress_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Hide count cells of 1 to MIN_COUNT - 1 (0 is shown); leave ``df`` untouched.

    Raises SuppressionError if no withholding can stop a small sum being recovered.
    """
    out = df.astype(object).copy()
    data_rows = [r for r in df.index if r not in _TOTAL_LABELS]
    data_cols = [c for c in df.columns if c not in _TOTAL_LABELS]
    for r in data_rows:
        for c in data_cols:
            if 0 < df.loc[r, c] < MIN_COUNT:
                out.loc[r, c] = HIDDEN
    total_col = next((c for c in df.columns if c in _TOTAL_LABELS), None)
    total_row = next((r for r in df.index if r in _TOTAL_LABELS), None)
    if total_col is not None:
        for r in data_rows:
            _protect_line(out, df, [(r, c) for c in data_cols], df.loc[r, total_col])
    if total_row is not None:
        for c in data_cols:
            _protect_line(out, df, [(r, c) for r in data_rows], df.loc[total_row, c])
    # A shown Total under the threshold would itself give away the sum of the hidden cells.
    if total_col is not None:
        for r in data_rows:
            if 0 < df.loc[r, total_col] < MIN_COUNT:
                out.loc[r, total_col] = HIDDEN
    if total_row is not None:
        for c in data_cols:
            if 0 < df.loc[total_row, c] < MIN_COUNT:
                out.loc[total_row, c] = HIDDEN
        if total_col is not None and 0 < df.loc[total_row, total_col] < MIN_COUNT:
            out.loc[total_row, total_col] = HIDDEN
    _close_leaks(out, df, total_row, total_col)
    return out


def suppress_stats(df: pd.DataFrame, n_col: str = "n") -> pd.DataFrame:
    """Hide a group's statistics when 0 < n < MIN_STAT, and its min/max when n < MIN_EXTREME.

    An empty group (n = 0) has no statistics to protect and keeps its row as is.
    """
    out = df.astype(object).copy()
    small = (df[n_col] > 0) & (df[n_col] < MIN_STAT)
    out.loc[small, :] = HIDDEN
    mid = (df[n_col] >= MIN_STAT) & (df[n_col] < MIN_EXTREME)
    for col in df.columns:
        if str(col).lower().endswith(("min", "max")):
            out.loc[mid, col] = HIDDEN_EXTREME
    return out


def bad_label(n_bad: int) -> str:
    """Integrity-check result: "none found" is the point of the check and
    identifies nothing; 1 to 4 offenders would point at specific scenes."""
    if n_bad == 0:
        return "none found"
    return HIDDEN if n_bad < MIN_COUNT else str(n_bad)


def shown(df: pd.DataFrame, name: str, kind: str = "counts", raw_dir: Path | str | None = None) -> pd.DataFrame:
    """Write the true table to ``raw_dir/name.csv`` (if given), return the safe copy."""
    if kind not in ("counts", "stats"):
        raise ValueError(f"kind must be 'counts' or 'stats', got {kind!r}")
    if raw_dir is not None:
        Path(raw_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(raw_dir) / f"{name}.csv")
    return suppress_counts(df) if kind == "counts" else suppress_stats(df)


STRIPPED_TAGS = ("frames", "scenario-level")


def clear_frame_outputs(nb: dict) -> dict:
    """Return a copy of a notebook dict with the outputs of ``frames``- and ``scenario-level``-tagged
    cells emptied."""
    out = copy.deepcopy(nb)
    for cell in out["cells"]:
        if any(tag in STRIPPED_TAGS for tag in cell.get("metadata", {}).get("tags", [])):
            cell["outputs"] = []
            cell["execution_count"] = None
    return out


def with_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Add a Total column and a Total row, so suppression can protect each row and column."""
    out = df.copy()
    out["Total"] = out.sum(axis=1)
    out.loc["Total"] = out.sum()
    return out


def count_text(value: int) -> str:
    """A count for prose: 0 is stated as "none", 1 to 4 are hidden as "<5"."""
    value = int(value)
    return "none" if value == 0 else (HIDDEN if value < MIN_COUNT else str(value))


def share_text(count: int, total: int) -> str:
    """A share for prose, as a percentage.

    Hidden like count_text when the count is small, and also when the complement
    (total minus count) is 1 to 4: "98.0%" of 100 would name the other 2. A complement
    of 0 is shown as 100.0%, as zero is stated elsewhere ("none").
    """
    count, total = int(count), int(total)
    if count < MIN_COUNT:
        return count_text(count)
    rest = total - count
    return NEARLY_ALL if 0 < rest < MIN_COUNT else f"{count / total:.1%}"


def mask_share_text(mask: np.ndarray) -> str:
    """Share of True entries of a boolean array, hidden when fewer than MIN_COUNT are True
    or fewer than MIN_COUNT are False."""
    mask = np.asarray(mask)
    return share_text(mask.sum(), mask.size)
