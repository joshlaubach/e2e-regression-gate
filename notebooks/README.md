`01_data_audit.ipynb` is the notebook to read first: a data audit of the 479
real WOD-E2E validation scenarios before any modelling. It follows the usual
order (goal, license and collection bias; inventory and schema; integrity
checks; raw look; camera statistics; label audit; ego motion; conditions, long
tail and what is missing; PCA, outliers and scenario tags; leakage and
subgroup bootstrap intervals; baselines and next steps). Items that need lidar,
boxes, maps, other road users or a second split are marked "not applicable /
not in this cache" with the reason. Every table passes through
`e2egate.data.disclosure`: counts under 5 show as `<5`, group statistics need
n >= 5 and min/max n >= 20, and the true tables are written to the gitignored
`data/audit_raw/`. Its headline numbers are also written to
`docs/data_audit_findings.md` (real runs only). The code is in `src/e2egate/audit/` and the thresholds in `configs/audit.yaml`; install the
package once (`uv pip install -e .`) so the notebook can import it. It reads the cache at
`data/cache`, or `E2E_CACHE_DIR` if set, and otherwise runs on a labelled
synthetic stand-in (force with `E2E_EDA_FORCE_SYNTHETIC=1`). Cells tagged
`frames` draw camera images when you run it; their outputs are removed before
commit by `scripts/pre-commit` (install with `make install-hooks`, or run
`python scripts/strip_frame_outputs.py notebooks/01_data_audit.ipynb`).

# Notebooks

`02_gate_walkthrough.ipynb` is a plain-language, cell-by-cell walkthrough
of the ship decision, written for a non-technical reader: what a driving
situation is, why testing two model versions on the same situations
matters, and how the SHIP / NO-SHIP / HOLD recommendation gets made,
including the reliability-vs-quality check and the power/MDE honesty
section. Statistical method names and justifications live in PLAN.md and
docs/writeup.md instead. It uses only seeded synthetic data (no Waymo
registration needed) and runs top to bottom with Restart & Run All.

`03_eda_and_results.ipynb` is an exploratory data analysis for a technical
reader: what the 479 real validation scenarios look like (bucket sizes,
routing commands, speeds, the driver's path versus the raters' trajectories,
rater agreement) and how the kinematic floor, the champion, the A/A replicate
and the int4 candidate score on them (RFS distributions, failures, paired
differences, the gate's intervals, and why small groups cannot be certified).
Each chart's "what this shows" line is computed from the data in its own
cell. It reads the real cache at `data/cache` when it exists; otherwise (or
with `E2E_EDA_FORCE_SYNTHETIC=1`) it generates a seeded synthetic stand-in and
tags every figure title `[SYNTHETIC]`. Charts of the real data are aggregates
plus six anonymous examples chosen by a fixed rule; no scenario IDs or camera
frames are shown. It needs the `report` extra (`uv pip install -e ".[report]"`,
which includes seaborn) and, to refresh the saved figures, the real cache and
scored predictions (`make data predict score`).
