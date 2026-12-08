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
`frames` draw camera images, and cells tagged `scenario-level` draw individual
scenarios' paths, when you run it; their outputs are removed before commit by
`scripts/pre-commit` (install with `make install-hooks`, or run
`python scripts/strip_frame_outputs.py notebooks/01_data_audit.ipynb`).

# Notebooks

`02_results_and_decision.ipynb` is the results notebook, written for a reader with a statistics
background and no driving-domain knowledge (it defines RFS, rater trajectory, bucket, int4/bf16 and
parse failure up front). Section 1 sets out how the ship decision is made: the paired design,
per-group PASS / FAIL / INCONCLUSIVE / NO-TEST verdicts, reliability versus quality, and the
SHIP / HOLD / NO-SHIP rule, with a labelled `[SYNTHETIC]` illustration of every verdict (the real
data cannot show a PASS). Sections 2 to 5 look at what the real 479 validation scenarios look like
(bucket sizes, routing commands, speeds, the driver's path versus the raters' trajectories, rater
agreement) and how the kinematic floor, the champion, the A/A replicate and the int4 candidate score
on them (RFS distributions, failures, paired differences). Section 6 is the gate's per-group table,
and section 7, "Decision", computes the recommendation and its reasons from that result with the same
call as `scripts/run_gate.py` (its `ship_recommendation:` line and verdict column). Each chart's
"what this shows" line is computed from the data in its own cell. Tables from real data pass through
`e2egate.data.disclosure` (small cells show as `<5`). It reads the real cache at `data/cache` when it
exists; otherwise (or with `E2E_EDA_FORCE_SYNTHETIC=1`) it generates a seeded synthetic stand-in and
tags every figure title `[SYNTHETIC]`. Committed charts of the real data are aggregates and plots of
per-scenario summary values without identifiers. The six example scenarios (chosen by a fixed rule)
and the overlay of all future paths are drawn when you run it, but those cells are tagged
`scenario-level` and their outputs are removed before commit, because permission to redistribute
them has not been established. No scenario IDs or camera frames are shown. The code is in
`src/e2egate/results/` and the settings in `configs/results.yaml` and `configs/gate.yaml`. It needs
the `report` extra (`uv pip install -e ".[report]"`, which includes seaborn) and, to refresh the saved
figures, the real cache and scored predictions (`make data predict score`).
