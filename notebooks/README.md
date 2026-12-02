# Notebooks

`01_gate_walkthrough.ipynb` is a plain-language, cell-by-cell walkthrough
of the ship decision, written for a non-technical reader: what a driving
situation is, why testing two model versions on the same situations
matters, and how the SHIP / NO-SHIP / HOLD recommendation gets made,
including the reliability-vs-quality check and the power/MDE honesty
section. Statistical method names and justifications live in PLAN.md and
docs/writeup.md instead. It uses only seeded synthetic data (no Waymo
registration needed) and runs top to bottom with Restart & Run All.

`02_eda_and_results.ipynb` is an exploratory data analysis for a technical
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
