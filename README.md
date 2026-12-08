# e2e-regression-gate

[![CI](https://github.com/joshlaubach/e2e-regression-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/joshlaubach/e2e-regression-gate/actions/workflows/ci.yml)

A regression benchmarking harness for end-to-end driving models: the gate that decides whether a new model version is allowed to ship. It is not a driving model.

It runs two versions of a model on the same expert-graded driving scenarios from the Waymo Open Dataset for End-to-End Driving, and gives each type of situation a verdict: PASS (shown to be no worse than the current model by more than a set margin), FAIL (shown to be worse by more than it) or INCONCLUSIVE (not enough evidence).

## Result on real data

A vision-language model at full precision against the same model quantized to 4 bits, on 479 validation scenarios: **HOLD, do not ship yet.**

| | Strict parser (result of record) | Keep first five (exploratory) |
|---|---|---|
| Parse failures out of 479, full precision / 4-bit | 72 / 143 | 20 / 6 |
| Mean score (RFS), full precision / 4-bit | 5.991 / 5.684 | 6.260 / 6.525 |
| Overall difference, 4-bit minus full precision | $-0.307$ $[-0.564, -0.052]$ | $+0.265$ $[+0.017, +0.518]$ |
| Overall verdict | INCONCLUSIVE | PASS |
| Recommendation | **HOLD** | **HOLD** |

- **What the gate caught:** with a strict parser the 4-bit model scores lower. The interval excludes zero but does not show the loss exceeds the 0.25-point margin.
- **Why:** mostly output format. 137 of its 143 unreadable answers have six coordinate pairs where five were asked for.
- **The sign flip:** keeping the first five pairs reverses the difference. The [rule](docs/keep_first_five_rule.md) was committed before scoring, but chosen after seeing the strict result, so it is exploratory.
- **Why it still does not ship:** in three safety-critical situation types (Construction, Pedestrians, Cut-ins) the intervals are too wide to show the 4-bit model is no worse than the margin, under either parser. With 15 to 52 scenarios each, they are also below the 60 the gate requires before it will certify a PASS, so no candidate could ship on this split. Both models also score below a constant-velocity physics baseline on average (7.057; a difference in means, not a tested comparison).

Read next: the [writeup](docs/writeup.md), the [results notebook](notebooks/02_results_and_decision.ipynb) (strict parser), [what the unreadable answers look like](docs/parse_failures.md), [how to reproduce a result](docs/reproducibility.md) and the [design doc](PLAN.md).

## Quickstart: see it work in 5 minutes, no Waymo registration needed

```
uv venv
uv pip install -e ".[dev,api]"
make demo
make test
```

`make` is a Makefile wrapper around plain `python` calls; see `Makefile`. On native Windows without `make` on PATH, run the two commands it wraps directly: `python scripts/run_demo.py` and `python -m pytest`. Everything here runs in the plain repo venv: no WSL2, no GPU, no Waymo registration.

`make demo` generates a small synthetic driving-scenario cache (no real Waymo data, no registration, no GPU), runs two synthetic model variants through the real RFS scoring code and the real statistical gate, and renders a full regression report to `examples/demo_report/`: verdict banner, per-bucket table, forest plot, score-distribution shift, A/A placebo section, power/MDE caveats. A committed copy of that output is already sitting there if you just want to look without running anything.

`make test` runs the full test suite, more than 600 tests covering schema and cache validation, the RFS metric cross-checked against Waymo's own implementation on synthetic scenarios (the vendored copy is pinned by hash), and 11 statistical test categories: decision error rates at the margin (false PASS and false FAIL with the true mean exactly on $-\delta$, at 15, 60 and 120 scenarios), a gross-breakage check on interval coverage, exact-vs-Monte-Carlo permutation p-values, Bonferroni correction, decision-zone truth tables, A/A placebo behavior, degenerate-input handling, a golden end-to-end regression test, an MDE power check, the reliability-vs-quality decomposition, and the ship-recommendation policy.

## The real-data path

Everything above runs on synthetic fixtures. To reproduce this project's actual real-data run, 479 real WOD-E2E validation scenarios, a real zero-shot vision-language model at full precision versus 4-bit quantized:

1. Register at [waymo.com/open](https://waymo.com/open) and run `gcloud auth login`.
2. `make data` streams and distills the real val split into a local eval cache. WSL2/Linux is required for this step only; see PLAN.md Section 4 and decision log D1-D2. It needs the separate `env-data` environment (Python 3.10, TensorFlow plus the Waymo package), built with the `--find-links` flag because the Waymo package pins a `jaxlib` that is not on PyPI:
   ```
   uv venv env-data --python 3.10
   uv pip install -e ".[data]" --python env-data/bin/python \
       --find-links https://storage.googleapis.com/jax-releases/jax_releases.html
   export WOD_E2E_GCS_BUCKET=gs://waymo_open_dataset_end_to_end_camera_v_1_0_0
   export PATH="$PWD/env-data/bin:$PATH"   # the download script calls python3 from PATH
   ```
3. `make predict` runs the four model variants (kinematic floor, champion, A/A replicate, quantized candidate); needs a CUDA GPU for the three VLM runs (Section 5).
4. `make score` scores every prediction against the real RFS oracle. This is pure Python/numpy with no special environment needed (Section 6.1, D15).
5. `make gate` and `make report` run the statistical gate and render the full report to `reports/`, which is gitignored since it's real-data output, not committed. They need matplotlib, which is not a core dependency (the Waymo package pins an old matplotlib, so the `data` extra cannot share it): install it with `uv pip install -e ".[report]"` in whichever environment you run them from.

The results of this run are summarised [above](#result-on-real-data).

## Repo layout

- `src/e2egate/data/`: eval-cache ingest, the 11-cluster taxonomy, the synthetic fixture generator, the data card renderer.
- `src/e2egate/models/`: the shared prediction schema and the four Section-5 model runs.
- `src/e2egate/eval/`: the RFS metric, a vendored copy of Waymo's own scorer plus a second implementation written from PLAN.md's formulas and cross-checked against it, and the scored-results schema.
- `src/e2egate/gate/`: the statistical machinery, percentile bootstrap, exact/Monte Carlo sign-flip permutation tests, Bonferroni correction, power/MDE honesty, the reliability-vs-quality decomposition, and the SHIP/NO-SHIP/HOLD decision policy.
- `src/e2egate/report/`: renders the per-group verdict table, forest plot, and score-distribution plots into a markdown and a self-contained HTML report.
- `src/e2egate/results/`: loading, analysis, figures and the computed decision behind `notebooks/02_results_and_decision.ipynb`.
- `src/e2egate/api/`: a small FastAPI service over the gate (see below).
- `src/e2egate/audit/`: the data audit behind `notebooks/01_data_audit.ipynb`, one module per purpose: `config` (typed `configs/audit.yaml`), `loading` (cache or synthetic stand-in, per-scenario arrays), `kinematics` (speed/acceleration/jerk, manoeuvres), `integrity` (checks), `labels` (rater agreement), `images` (camera statistics), `tagging` (proxy tags and cross-tabs), `mining` (PCA, outliers), `resampling` (ICC, bootstrap over sequences), `plots`, and `display` (notebook report and the findings document). Small-cell suppression lives in `src/e2egate/data/disclosure.py`.
- `notebooks/`: two notebooks, read in order. `01_data_audit.ipynb` is the first-look data audit of the real cache (integrity, camera and label statistics, motion, conditions, leakage), with small-cell suppression on every table; its findings are summarised in `docs/data_audit_findings.md`. `02_results_and_decision.ipynb` explains how the ship decision is made (paired design, per-group verdicts, reliability versus quality, with a labelled synthetic illustration of every verdict), looks at the real 479-scenario cache and at how the four models score on it, and ends with a "Decision" section whose recommendation and reasons are computed by the gate code (the same call as `scripts/run_gate.py`); it falls back to labelled synthetic data when no cache is present, and its key aggregate figures are saved to `docs/figures/`. Additive to the CLI path, not a replacement for it.
- `configs/`: `gate.yaml` (statistical gate) and `audit.yaml` and `results.yaml` (thresholds, seeds and paths for the two notebooks). Model settings, including the pinned Hugging Face revision, live in code (`src/e2egate/models/`) and in each run's provenance record.
- `archive/`: completed planning documents and a retired refactoring tool from the AI-assisted build, kept for the record; not maintained or run by CI.
- `docs/data_card.md`, `docs/writeup.md`, `docs/results_detail.md`: what's in the eval cache, the technical writeup with the self-critique section, and the full account of the results.
- `docs/reproducibility.md`, `docs/published_run.json`, `constraints-*.txt`: run records, pinned versions and what can be replayed.
- `docs/keep_first_five_rule.md`, `docs/keep_first_five_results.md`: the exploratory parser-repair comparison.
- `docs/parse_failures.md`: what the models' unreadable and degenerate answers look like (generated by `scripts/classify_failures.py`).
- `examples/demo_report/`: a committed sample report built entirely from synthetic fixtures.

## Running the API

```
uv pip install -e ".[api]"
uvicorn e2egate.api.app:create_app --factory --port 8000
```

`GET /power` answers sample-size questions and `POST /gate` runs the gate on rows you send; the service holds no dataset content. It has no authentication or rate limiting, so put those in front of it before exposing it. Details: [src/e2egate/api/README.md](src/e2egate/api/README.md).

## Running the data audit

```
uv pip install -r requirements-audit.txt     # pinned versions used for the real-data run
uv pip install -e . --no-deps                # makes e2egate importable; the notebook edits no sys.path
make install-hooks                           # strips camera frames from notebook outputs at commit
make audit                                   # jupyter nbconvert --execute --inplace notebooks/01_data_audit.ipynb
make lint && python -m pytest                # ruff, then the whole suite (pytest finds src/ itself)
```

The notebook reads the cache at `data/cache` (or `E2E_CACHE_DIR`); without one it runs on a labelled synthetic stand-in (force it with `E2E_EDA_FORCE_SYNTHETIC=1`). Thresholds and seeds are in `configs/audit.yaml`. On a real run it writes the unsuppressed tables to `data/audit_raw/` (gitignored) and `docs/data_audit_findings.md`.

## Conventions

Every markdown and code file contains only ASCII characters, enforced by `tests/test_ascii.py`. All mathematical notation uses KaTeX, `$...$` inline or `$$...$$` display.

The real-data path uses two Python environments: `env-data` (Linux/WSL2, TensorFlow plus official Waymo tooling, needed for Phase 1 ingest) and `env-model` (PyTorch, needed for the three VLM prediction runs). The RFS scorer and the entire statistical gate need neither; they run in the plain repo venv. Artifacts flow between environments as parquet or JSON files.

Nothing large lives in git. Raw data, caches, model weights, and real-data-derived reports are gitignored and reproduced via `scripts/`. Synthetic fixtures and their outputs (`examples/demo_report/`) are small and committed. The deliberate exceptions are `notebooks/01_data_audit.ipynb`, `docs/data_audit_findings.md`, `notebooks/02_results_and_decision.ipynb` and `docs/figures/`: their saved outputs come from the real cache. They hold aggregate tables and charts (counts, distributions, intervals), including scatter and distribution plots of per-scenario summary values such as speed, forward distance or principal-component scores, with no scenario identifiers, drawn trajectories or camera frames. Figures that draw individual scenarios' paths (in the audit notebook, an overlay of driver paths and four example scenarios; in the results notebook, an overlay of all 479 future paths and six example scenarios) are not committed: their cells are tagged `scenario-level` and have no saved output, because permission to redistribute them has not been established. `tests/test_results_notebook.py` and `tests/test_data_audit_notebook.py` check that the committed outputs carry no scenario identifiers, local paths, JPEG images or outputs from `frames`- or `scenario-level`-tagged cells; the audit notebook additionally suppresses small cells (`<5`) in every table, and a pre-commit hook (`make install-hooks`) strips the outputs of tagged cells. If you reuse them, the Waymo Dataset License Agreement for Non-Commercial Use still applies.

## License and attribution

The code is Apache-2.0; see [LICENSE](LICENSE). The license covers only the code in this repository. `src/e2egate/eval/_vendor/rater_feedback_utils.py` is a vendored, unmodified copy of Waymo's own Apache-2.0-licensed RFS scoring code; see its file header and PLAN.md D15 for why it's vendored rather than imported from pip.

This project uses the Waymo Open Dataset for End-to-End Driving (WOD-E2E), licensed by Waymo for non-commercial use only and requiring registration at [waymo.com/open](https://waymo.com/open). The repository's current files contain no dataset files, camera frames, drawn trajectories, scenario identifiers or model weights. The committed notebooks, `docs/figures/` and the docs contain results derived from the dataset: aggregate statistics, benchmark scores and plots of per-scenario summary values without identifiers (see above).

The champion and candidate model is Qwen2.5-VL-3B-Instruct, released under Alibaba's Qwen Research License Agreement, non-commercial use only, not Apache-2.0 (the similarly-named 7B model in the same family is Apache-2.0; this project does not use it). No model weights are redistributed here; `scripts/run_predictions.py` pulls them directly from Hugging Face.

This work was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at [waymo.com/open/terms](https://waymo.com/open/terms/), and your access and use of such work are governed by the terms and conditions therein.

This project is independent research and personal experimentation, and is not affiliated with or endorsed by Waymo.
