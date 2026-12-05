# Reproducing a result

## What each step records

`run_predictions.py`, `score_predictions.py`, `run_gate.py`, `classify_failures.py` and
`run_keep_first_five.py` write `<output>.run.json` beside their output (code: `src/e2egate/provenance.py`).
A record holds the code commit, library versions, GPU (for model runs), settings, the sha256 of the output
and of every input, and each input's own record, so a gate result traces back to the predictions. It holds
no paths and no dataset content.

- Model weights and processor load from a pinned snapshot, `HF_REVISION` in `models/qwen_zeroshot.py`.
- A file that changed after it was recorded is rejected.
- `run_gate.py` refuses to compare two runs whose records differ in model revision, libraries, Python or
  cache index (`--allow-mismatch` overrides, and is itself recorded). A side with no record gets a warning.

## The published run

The published predictions (1 December 2026) were made before records existed. [`published_run.json`](published_run.json)
was written afterwards and says so. It rests on no package in the model environment having been installed or
reinstalled after the first prediction file was written. It lists the model revision, library versions and the
sha256 of each prediction file. Exact environments: `constraints-model.txt` and `constraints-analysis.txt`.
The scoring and notebook versions are those of the analysis environment as it stands, not a record made at run time.

Replay check, 4 December 2026: the first 40 scenarios were predicted again for the champion and the candidate
from a clean checkout with the pinned snapshot. All 80 answers matched the saved ones in text, waypoints, parse
flag and config hash. This is a sample on the same machine, not a full rerun.

The parse-failure and keep-first-five reports have their own records beside them. Their inputs show `"run": null`
because the predictions predate records; match their sha256 against `published_run.json`.

## What still cannot be replayed

The July 2026 run, quoted as history in the writeup and `PLAN.md`, has no record. Its library versions were not
kept in full, so why its text differs from the December run remains unexplained.
