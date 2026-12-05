# Blueprint: e2e-regression-gate, next stage

Objective: take the portfolio repo from "audit notebook refactored" to "two clean notebooks,
a small API, CI, and figure-returning plots ready for a website", using an Opus lead that
plans and integrates and Haiku/Sonnet subagents that execute steps in parallel git worktrees.

Status: v2, approved and complete: steps 0 to 7 are merged (PR #17). Owner: Opus lead.
Created 2026-12-01. Mode: full (git + gh available, remote joshlaubach/e2e-regression-gate,
default branch `main`).

## How to read this plan

Every step is self-contained: a fresh agent can execute it from its own section plus the
"Rules every step follows" section, without reading the conversation or other steps. Steps
are one PR each. The lead (Opus) owns Step 0, all real-data verification, all merges into
`main` (which the user approves), and Step 7.

## Rules every step follows (read before any step)

These are invariants. A step that breaks one is not done.

1. **License and privacy.** The data is the Waymo Open Dataset for End-to-End Driving
   (non-commercial license) and the repo is PUBLIC. Never commit raw data, camera frames,
   scenario IDs, per-scenario rows, local paths or model weights. Notebook outputs may hold
   only aggregates and anonymous examples. Every table shown from real data goes through
   `src/e2egate/data/disclosure.py` (counts under 5 shown as `<5`; group statistics need
   n >= 5; min/max need n >= 20). Cells that draw camera frames carry the `frames` tag.
2. **ASCII only** in every tracked text file (`tests/test_ascii.py`). Math in KaTeX.
3. **No `sys.path` edits** in notebooks or scripts. The package is importable via
   `pip install -e .`; pytest finds `src/` through `pythonpath = ["src"]` in pyproject.
   Notebook-executing tests pass `PYTHONPATH=<repo>/src` to the kernel's environment.
4. **Logic in `src/`, story in notebooks.** Notebooks call package functions; thresholds,
   seeds and paths live in `configs/*.yaml`.
5. **Behaviour-preserving steps are proven, not asserted.** Before editing, record the
   notebook's outputs; after, re-run and diff (text verbatim, figures by PNG sha256, raw
   tables byte for byte). The method and scripts are in "Baseline-diff method" below.
6. **Tests:** pytest, AAA style, descriptive names. New logic gets tests first (RED, then
   GREEN). Run the whole suite with `python -m pytest` before opening a PR.
7. **Lint:** `ruff check` and `ruff format --check` clean on every file the step touches.
   Always use the pinned version: `uvx ruff@0.17.6 ...` (the same version CI installs);
   config is in pyproject `[tool.ruff]`.
8. **Scope:** touch only the files listed under "Owns". If another file must change,
   stop and report it to the lead instead of editing it (parallel steps own those files).
9. **No deletions or public-interface changes** unless the step says so. Existing
   functions keep their signatures; new behaviour is added beside them.
10. **Git:** branch `step-<n>-<slug>` from `main` (after Step 0 merges); conventional
    commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `ci:`); NO `Co-Authored-By`
    trailer on commits (user decision 2026-12-01); push and open a PR
    into `main` with `gh pr create`; the PR body ends with
    `Generated with [Claude Code](https://claude.com/claude-code)`. Never merge; the user
    merges. Never use `--no-verify`.
11. **Report back** in the final message: what changed, the verification commands run with
    their results, anything that could not be verified, and any file outside "Owns" that
    needs a change.
12. **Notebook outputs.** Subagents never commit outputs from a real-data run (they cannot
    produce one). For a notebook whose committed outputs come from real data: a step that
    edits only markdown leaves every code cell's source and outputs byte-identical; a step
    that edits code cells commits that notebook with ALL outputs cleared
    (`jupyter nbconvert --clear-output --inplace <nb>`), and the lead re-executes it on the
    real cache, strips frames, and commits the real outputs on the same PR branch before
    the user merges. Never commit synthetic outputs into a notebook that ships real ones.

### Environment notes (all steps)

- Windows host; the default `python` on PATH has a STALE editable install of `e2egate`
  pointing at another folder. Always run `python -m pytest` from the repo root (pytest's
  `pythonpath` setting puts this checkout's `src/` first). For ad-hoc scripts, set
  `PYTHONPATH=<absolute repo path>/src`.
- The real data lives only in WSL2 (`<wsl-clone>/data/`, a separate
  clone on `main`). Subagents do NOT run real-data jobs; they verify on the synthetic
  fallback (`E2E_EDA_FORCE_SYNTHETIC=1`). The lead runs real-data verification.
- `make` is not installed on the Windows shell; run the underlying commands directly.

### Baseline-diff method (behaviour-preserving steps)

Use `scripts/dev/notebook_outputs.py` (added in Step 0); do not write your own.

1. Before editing: `python scripts/dev/notebook_outputs.py dump <nb.ipynb> before.json`
   (executes the notebook on the synthetic fallback in a fresh kernel and records every
   output: stream text, `text/plain`, `text/markdown`, `text/html` verbatim, `image/png`
   as sha256, in cell order). Keep `before.json` outside the repo.
2. After editing: `... dump <nb.ipynb> after.json`, then
   `python scripts/dev/notebook_outputs.py compare before.json after.json`. The script
   masks only the named volatile patterns defined in it (wall-clock timings such as
   "read in X s (Y ms per scenario)" and "takes Z ms", and temporary-directory paths).
   Any other difference is a behaviour change: stop and report it.
3. The lead repeats this on the real cache in WSL after merge, plus a byte compare of
   `data/audit_raw/*.csv` and a diff of `docs/data_audit_findings.md`.

## Dependency graph and waves

```
Step 0 (lead) --+--> Step 1  lint cleanup ............ Haiku  -+
                +--> Step 2  01 glossary + findings ... Sonnet -+--> Step 6 plots return figures (Sonnet)
                +--> Step 3a.1 results pkg: config+loading  Sonnet --> Step 3a.2 analysis+plots+nb (Sonnet) --> Step 3b merge (Sonnet)
                +--> Step 4  FastAPI service .......... Sonnet -|
                +--> Step 5  CI workflow .............. Haiku  -+
                                                                 \--> Step 7 integration + final review (lead)
```

| Wave | Steps (parallel within a wave) | Why grouped |
|---|---|---|
| 0 | 0 | everything else branches from it |
| 1 | 1, 2, 3a.1, 4, 5 | disjoint file ownership (table below) |
| 2 | 3a.2 (after 3a.1), 6 (after 2) | 3a.2 builds on 3a.1's package; 6 edits 01's code cells, 2 edits 01's markdown cells, and two branches editing one .ipynb JSON is not safe to merge |
| 3 | 3b (after 3a.2) | edits 3a.2's notebook |
| 4 | 7 | needs everything merged |

### File ownership (parallel safety)

| Step | Owns (only these may change) |
|---|---|
| 1 | `tests/test_schema.py`, `tests/test_synthetic.py`, `tests/test_prediction_schema.py`, `tests/test_qwen_zeroshot.py` |
| 2 | `notebooks/01_data_audit.ipynb` (markdown cells only; outputs untouched) |
| 3a.1 | new `src/e2egate/results/{__init__,config,loading}.py`, new `configs/results.yaml`, new `tests/test_results_config_loading.py` |
| 3a.2 | `src/e2egate/results/` (new `analysis.py`, `plots.py`), new `tests/test_results_analysis.py`, `tests/test_results_plots.py`, `notebooks/03_eda_and_results.ipynb`, `tests/test_eda_notebook.py` |
| 4 | new `src/e2egate/api/` package, new `tests/test_api.py`, `pyproject.toml` (only: add an `api` extra) |
| 5 | new `.github/workflows/ci.yml` |
| 3b | `notebooks/02_gate_walkthrough.ipynb` (delete), `notebooks/03_eda_and_results.ipynb` (rename/rewrite to `02_results_and_decision.ipynb`), `src/e2egate/results/`, `tests/test_eda_notebook.py`, `notebooks/README.md`, `README.md` (notebooks paragraph only) |
| 6 | `src/e2egate/audit/plots.py`, `notebooks/01_data_audit.ipynb` (code cells only), `tests/test_audit_plots_display.py`, `tests/test_data_audit_notebook.py` |
| 7 | anything (lead only) |

Rule: `pyproject.toml` is shared; only Step 4 edits it in wave 1 (one new `[project.optional-dependencies]` key). Any other step that needs a dependency reports it instead.

## Model tiers

| Step | Model | Reason |
|---|---|---|
| 0, 7 | Opus (lead) | commits, merges, real-data verification, final review |
| 1, 5 | Haiku | mechanical, fully specified |
| 2, 3a.1, 3a.2, 3b, 4, 6 | Sonnet | judgement: writing for an audience, behaviour-preserving refactor, API design |
| reviews | `python-reviewer`, `fastapi-reviewer`, `security-reviewer`, `mle-reviewer` (Sonnet, per their agent files) | review every PR before the user merges |

---

## Step 0. Commit the current work and open the base PR (lead, Opus)

**Context brief.** Branch `feat/eda-notebook` holds uncommitted work: the new data-audit
notebook `notebooks/01_data_audit.ipynb` (thin, calls `src/e2egate/audit/`), the
`e2egate.audit` package, `configs/audit.yaml`, the disclosure helpers, the frame-stripping
hook (`scripts/pre-commit`, `scripts/strip_frame_outputs.py`), the renumbering of the
older notebooks to `02_gate_walkthrough` and `03_eda_and_results`, new tests, README and
Makefile updates, `requirements-audit.txt`, and this plan. Worktrees branch from committed
history, so nothing below can start until this is committed and merged.

**Tasks**
1. Re-run `python -m pytest` and `uvx ruff@0.17.6 check` on the audit files; both must pass.
2. Add `scripts/dev/notebook_outputs.py` (subcommands `dump` and `compare`, as described in
   "Baseline-diff method"; volatile-pattern masks defined as named regexes at the top of
   the file) with a small test, so every step uses the same diff tool.
3. Check `git status`: no `data/`, no frames, no `.env`, nothing under `/data/`.
4. Confirm with the user, then commit in logical commits (feat: audit package; refactor:
   notebook; test: audit tests; docs: README/plan; chore: hooks/Makefile/requirements).
5. Push, open a PR `feat/eda-notebook -> main`, run the review agents on it, report.
6. User merges. Record the merge commit SHA here.

**Verify:** `gh pr checks` (none yet; CI arrives in Step 5), `git log main --oneline -1`.
**Exit:** PR merged into `main`; `main` contains all the above.
**Rollback:** revert the merge commit on `main`.

---

## Step 1. Lint cleanup of four older test files (Haiku)

**Context brief.** `uvx ruff check tests` reports 5 findings in files written before the
ruff config existed: `tests/test_prediction_schema.py:15` UP045 (use `X | None`),
`tests/test_qwen_zeroshot.py:133` B905 (`zip()` without `strict=`), `tests/test_schema.py:5`
I001 (import order), `tests/test_schema.py:143` B018 (useless expression),
`tests/test_synthetic.py:5` I001. Ruff config is in `pyproject.toml` `[tool.ruff]`.

**Tasks**
1. Run `uvx ruff check <the 4 files>` and read each finding in context.
2. Fix I001 and UP045 with `uvx ruff check --fix`. Fix B905 by adding `strict=True` only
   if both iterables must be equal length (read the test), else `strict=False`, and say
   which. B018: if the bare expression is meant to assert something (e.g. trigger an
   exception or check an attribute exists), make that explicit (`assert ...` or
   `pytest.raises`); do not just delete it. Explain the choice in the PR.
3. Run `uvx ruff format` on the 4 files only.

**Verify:** `uvx ruff@0.17.6 check tests` -> clean; `python -m pytest tests/test_schema.py
tests/test_synthetic.py tests/test_prediction_schema.py tests/test_qwen_zeroshot.py -q`
-> same pass/skip counts as before the change (record them first and put the before and
after counts in the PR body).
**Exit:** both clean; no test behaviour change. **Rollback:** close the PR.

---

## Step 2. Glossary and key-findings box in the data-audit notebook (Sonnet)

**Context brief.** `notebooks/01_data_audit.ipynb` audits the 479-scenario WOD-E2E
validation cache. Its reader has an MS in Applied Statistics & Data Science: statistics
terms (bootstrap, ICC, design effect, PCA, z-score, k-NN, Bonferroni, CI) need NO
explanation. Driving-domain, dataset and imaging terms DO. The notebook's committed
outputs come from a real-data run and must not change; this step edits markdown cells only.
All real numbers are in `docs/data_audit_findings.md` (generated from the same run).

**Tasks**
1. Read the notebook (markdown and the saved "What this shows" outputs) and
   `docs/data_audit_findings.md`.
2. Add, right after the title cell, a "Key findings" markdown cell: 5 to 7 bullets in plain
   sentences. Every number must be copied verbatim from `docs/data_audit_findings.md`; the
   only exception is a count you get by counting items in a list that the doc prints (say
   so in a comment in the cell source). Respect suppression: never turn a `<5` into a
   value. Required bullets and their exact source strings in the doc:
   - rater paths overrun / truncate the horizon: "95.5% of rater paths run one step past
     it" and "4.3% of rater paths stop early"; integrity table row "a rater trajectory
     stops before the 5 s horizon (truncated) | 62 | 479";
   - routing commands: "GO_STRAIGHT 89.1%";
   - thin types: the list after "Types below 60 scenarios (too few for the gate to certify
     a PASS):" (8 names; the count 8 is the counted exception) and "10 of 11 scenario
     types are present";
   - dark-looking scenes: "Dark-looking scenes: 28.0%";
   - limitation: only the validation split is cached (stated in the section 2 note).
3. Add a "Glossary (domain terms)" markdown cell after Key findings, one line each, for:
   ego vehicle, ego frame (x forward, y left, origin rear axle, t = 0 decision time),
   routing command, 4 Hz sampling, scenario type / long tail, WOD-E2E, logged future
   (ground truth), rater trajectory and rater score, RFS (the rater-feedback score:
   trajectory-to-rater-trajectory similarity weighted by human scores; see
   `src/e2egate/eval/` and PLAN.md), Laplacian variance as a sharpness measure, JPEG
   draft decoding. Keep all definitions in the glossary; do not repeat them elsewhere.
4. Use nbformat to insert/edit markdown cells; never re-execute the notebook; never touch
   code cells or outputs. Add a sentence to the Key findings cell saying the numbers come
   from the committed real-data run and where to regenerate them.

**Verify:** a script asserting every code cell's `source` and `outputs` are byte-identical
to `main` (compare with `git show main:notebooks/01_data_audit.ipynb`);
`python -m pytest tests/test_data_audit_notebook.py tests/test_ascii.py -q`; every number
in the Key findings cell appears verbatim in `docs/data_audit_findings.md` (scripted check;
the single counted exception is whitelisted by value in the script).
**Exit:** all three pass. **Rollback:** close the PR.

---

## Step 3a.1. Results package: config and loading (Sonnet)

**Context brief.** `notebooks/03_eda_and_results.ipynb` (779 lines of code in 25 cells, 44
saved real-data outputs, figures saved to `docs/figures/`) analyses how four models score
on the 479 real scenarios: kinematic floor, champion (Qwen2.5-VL-3B bf16), A/A replicate,
int4 candidate. It edits `sys.path`, defines about 12 helpers inline and has its own
cache/synthetic loading (cells 1, 2 and 4: `REAL_CACHE`, `REAL_COUNTS`, `MODEL_IDS`,
`noisy_rows`, the scored-prediction loading). This step moves ONLY configuration and
loading into a package, with tests; the notebook is not touched (Step 3a.2 rewires it).
Model to copy: `src/e2egate/audit/config.py` and `loading.py` and their tests.

**Tasks**
1. Read cells 1 to 4 of the notebook and `src/e2egate/audit/{config,loading}.py`.
2. Create `configs/results.yaml` (model ids per role for real and synthetic runs, colours,
   seeds, synthetic bucket counts, every numeric constant those cells use) and
   `src/e2egate/results/config.py` (frozen dataclasses, `load_results_config(path)`,
   unknown/missing keys raise).
3. Create `src/e2egate/results/loading.py` with functions that reproduce those cells
   exactly: open the real cache or build the synthetic one, load or compute the scored
   predictions per role, build the synthetic model rows (`noisy_rows`). Reuse
   `e2egate.audit.loading` only where the result is provably identical; otherwise port the
   notebook's code as is and note the duplication in the PR (do not choose between them).
4. Tests first: `tests/test_results_config_loading.py` (config round trip and errors;
   synthetic loading deterministic for a seed; shapes and role keys; real-cache path
   selection with a temporary cache).

**Verify:** `python -m pytest tests/test_results_config_loading.py -q`; a script that
executes cells 1 to 4 of the ORIGINAL notebook on the synthetic fallback and compares
their resulting `index_df` and per-role score frames with the new functions' output
(`pandas.testing.assert_frame_equal`); `uvx ruff@0.17.6 check/format --check` on owned files.
**Exit:** all pass; notebook unchanged. **Rollback:** close the PR.

---

## Step 3a.2. Results package: analysis, plots, thin notebook (Sonnet)

**Depends on:** 3a.1 merged. **Context brief.** After 3a.1, `src/e2egate/results/` has
`config.py` and `loading.py`. The notebook `notebooks/03_eda_and_results.ipynb` still holds
its analysis and plotting inline (helpers such as `tag`, `headline`, `caption`, `hbox`,
`save_aggregate`, `summarize`, `path_length`, `realistic_d`, `xy`, `have`). It writes
aggregate figures to `docs/figures/` on real runs only. `tests/test_eda_notebook.py` runs
it on the synthetic fallback and checks labels, IDs, paths and figure count (>= 16).

**Tasks**
1. Record the synthetic baseline with `scripts/dev/notebook_outputs.py dump`.
2. Tests first, then `src/e2egate/results/analysis.py` (paired differences, failure
   transitions, summaries) and `plots.py` (house style; every title through a tag
   function; functions RETURN the figure and the notebook calls `plt.show()`). Do NOT
   import `e2egate.audit.plots` (Step 6 changes it in parallel).
3. Rewrite the notebook: one first cell with all imports (stdlib, third party, local), no
   `sys.path`, narrative markdown and "what this shows" text verbatim, logic via the
   package. Keep `docs/figures/` writing real-only.
4. Update `tests/test_eda_notebook.py`: pass `PYTHONPATH=<repo>/src` to the kernel via
   `monkeypatch.setenv`, keep every existing guard.
5. Synthetic baseline `compare` must be IDENTICAL. Then clear all outputs (rule 12) and
   commit. The lead re-executes on the real cache, diffs against the committed real
   outputs on `main`, and commits the real outputs to this branch.

**Verify:** `notebook_outputs.py compare` IDENTICAL; `python -m pytest -q` green;
ruff clean on owned files. **Exit:** above plus the lead's real-data diff identical.
**Rollback:** close the PR.

---

## Step 3b. Merge the walkthrough into one results-and-decision notebook (Sonnet)

**Depends on:** 3a.2 merged. **Context brief.** `notebooks/02_gate_walkthrough.ipynb` is a
plain-language explainer of the ship decision on 132 synthetic situations (no real data,
no saved outputs, no test; ends `RECOMMENDATION: NO-SHIP`). After 3a.2,
`03_eda_and_results` is a thin notebook over `src/e2egate/results/`. The user wants ONE
results notebook for a reader with an MS in Applied Stats & DS: the walkthrough's
conceptual setup (paired design, per-category verdicts, PASS/FAIL/INCONCLUSIVE zones,
reliability-vs-quality) becomes the opening, and the notebook ends on the real decision.
On the real data the gate's recommendation is HOLD; its two reasons are the int4 model's
parse failures and buckets too small to certify.

**Tasks**
1. Create `notebooks/02_results_and_decision.ipynb` from 3a.2's notebook plus the
   walkthrough's concepts, condensed for a statistician (drop lay analogies, keep the
   design logic).
2. Synthetic illustration cells are allowed only where real data cannot show a concept
   (for example a PASS example). They must use only `e2egate.data.synthetic` or
   `e2egate.results.loading`'s synthetic builders, label every figure title and printed
   table `[SYNTHETIC]`, and never mix synthetic and real rows in one table or figure.
3. Closing section "Decision": the recommendation and its reasons computed from the data
   (never typed in).
4. Delete `02_gate_walkthrough.ipynb` and `03_eda_and_results.ipynb` (approved by this
   plan; still shown in the PR for the user's merge decision).
5. Rename/update `tests/test_eda_notebook.py` for the new notebook; add a leak test like
   `test_run_leaks_no_ids_or_paths` that also covers the synthetic illustration cells;
   update `notebooks/README.md` and the notebooks paragraph of `README.md`.
6. Commit with outputs cleared (rule 12); the lead adds the real-data outputs.

**Verify:** `python -m pytest -q` green; fresh-kernel synthetic run passes. Lead check on
real data: the notebook's decision equals the `ship_recommendation:` line printed by
`scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_int4 --out
data/scores/gate_champion_vs_int4.csv` (the `make gate` command), and its per-group
verdicts equal that CSV's verdict column.
**Exit:** above, plus `git grep -n "gate_walkthrough\|03_eda"` returns only historical
mentions (PLAN.md decision log). **Rollback:** close the PR.

---

## Step 4. FastAPI service over the gate (Sonnet)

**Context brief.** `src/e2egate/gate/` holds the statistics:
`decisions.run_gate(control_df, treatment_df, config, covariates_df=None, rng_seed=0) ->
GateResult` (per-group `table` and `ship_recommendation`; inputs are scored-prediction
tables with the columns in `src/e2egate/eval/scoring.SCORED_COLUMNS`; every row's
`cluster` must be one of `e2egate.data.taxonomy.CLUSTERS`), `config.load_gate_config(path)`
reads `configs/gate.yaml`, and `power.py` has `mde_normal_approx(n, sigma,
alpha_corrected, power_target)` and `n_star_normal_approx(sigma, delta, alpha_corrected,
power_target)`; `n_star_normal_approx` returns `inf` when the target is unreachable and
`mde_normal_approx` returns `nan` for n < 2. `configs/` is NOT inside the installed wheel
(hatch packages only `src/e2egate`). `run_gate` raises `ValueError` whose messages can
contain scenario ids. The API is for a future personal-website demo and must serve NO
Waymo data.

**Tasks**
1. Use the `docs-lookup` agent (Context7) to confirm current FastAPI and Pydantic v2 usage
   and pick minimum versions; follow the `fastapi-patterns` and `api-design` skills.
2. Tests first (`tests/test_api.py` starts with `pytest.importorskip("fastapi")` so CI
   without the extra skips instead of failing; uses FastAPI `TestClient`), then
   `src/e2egate/api/`: `app.py` (`create_app(gate_config: GateConfig | None = None)`;
   when None, load from env `E2E_GATE_CONFIG`, default `<repo>/configs/gate.yaml`, once at
   startup; fail fast with a clear message if missing), `schemas.py`, `routes.py`.
3. `GET /power?n=&sigma=&delta=&alpha_corrected=&power=`: `n` int >= 2, sigma >= 0,
   delta > 0, 0 < alpha_corrected < 1 (the per-group, already Bonferroni-corrected level;
   say so in the OpenAPI description), 0 < power < 1. Returns `{n_star, mde_at_n,
   achievable}`; non-finite values are returned as `null` with `achievable: false`
   (Starlette's JSON encoder rejects inf/NaN). 422 on bad input.
4. `POST /gate`: body = control and treatment lists of scored rows (fields =
   `SCORED_COLUMNS`, `cluster` validated as an enum of `taxonomy.CLUSTERS`), optional
   integer seed. At most 1,000 rows per side (the gate runs bootstrap and permutation work
   per group; document that rate limiting and timeouts belong to the deployment). Returns
   the gate table and recommendation in an envelope `{data, error}`. Errors are generic
   text (never echo request content or scenario ids); log details server side. No file
   paths accepted, nothing persisted.
5. `GET /health`. Add to `pyproject.toml`: `api = ["fastapi>=<v>", "uvicorn>=<v>",
   "httpx>=<v>", "pytest-cov>=<v>"]` (versions from task 1).
6. `src/e2egate/api/README.md`: how to run (`uvicorn e2egate.api.app:create_app
   --factory`) and one synthetic example request.

**Verify:** `pip install -e ".[api]"` then `python -m pytest tests/test_api.py -q
--cov=e2egate.api --cov-report=term-missing` (>= 80% lines); ruff clean on owned files;
`fastapi-reviewer` and `security-reviewer` agents on the diff with no CRITICAL/HIGH open.
**Exit:** above. **Rollback:** close the PR.

---

## Step 5. GitHub Actions CI (Haiku)

**Context brief.** No CI exists. Tests run with `python -m pytest` (about 4 to 5 minutes;
some execute notebooks on synthetic data via nbclient, which needs a Jupyter kernel named
`python3`). Lint scope for now is the Makefile variable `AUDIT_FILES` (audit package,
disclosure, strip script, notebook 01 and their tests). Install: `pip install -e ".[dev]"`.

**Tasks**
1. Create `.github/workflows/ci.yml`: on push and pull_request to `main`;
   ubuntu-latest; Python 3.12; pip cache; `pip install -e ".[dev]"`;
   `python -m ipykernel install --user --name python3`.
   - Job `lint`: `pip install ruff==0.17.6`, then `ruff check` and `ruff format --check` on
     the `AUDIT_FILES` list (copy it into the workflow; do not edit the Makefile).
   - Job `test`: `python -m pytest -q` with env `MPLBACKEND=Agg`; `timeout-minutes: 20`.
2. Pin actions to major tags (`actions/checkout@v4`, `actions/setup-python@v5`).
3. No secrets, no data download, no GPU.

**Verify:** `uvx --from actionlint-py actionlint .github/workflows/ci.yml` (report if
unavailable); after push, `gh pr checks` green on the PR. **Exit:** CI green on its own PR.
**Rollback:** close the PR.

---

## Step 6. Audit plot functions return figures (Sonnet)

**Depends on:** 2 merged. **Context brief.** `src/e2egate/audit/plots.py` functions draw and
call `plt.show()`; the future website/API needs the `Figure` object. The notebook
`notebooks/01_data_audit.ipynb` calls them; its committed outputs come from a real run.

**Tasks**
1. Record the synthetic baseline with `scripts/dev/notebook_outputs.py dump`.
2. Change each plot function to build the figure and `return fig` without calling
   `plt.show()` or `plt.close()`; arguments unchanged; return type documented.
3. In the notebook, every plotting call is a statement followed by `plt.show()` (for
   example `fig = plots.birds_eye(...)` then `plt.show()`), never the cell's last bare
   expression (that would display the figure twice). Add `import matplotlib.pyplot as plt`
   to the first cell. Frame-drawing calls stay in `frames`-tagged cells.
4. Update `tests/test_audit_plots_display.py` to assert on the returned figure and close
   it (`plt.close(fig)`); keep the `tests/test_data_audit_notebook.py` guards working.
5. Synthetic `compare` must be IDENTICAL (PNG hashes included). Commit with outputs
   cleared (rule 12); the lead re-executes on real data and commits the outputs.

**Verify:** `notebook_outputs.py compare` IDENTICAL; `python -m pytest -q` green; ruff clean.
**Exit:** above plus the lead's real-data diff identical. **Rollback:** close the PR.

---

## Step 0b. Fix the PR #4 review findings (Sonnet, lead verifies)

**Inserted 2026-12-01 (mutation: insert).** **Depends on:** Step 2 merged (both edit
`notebooks/01_data_audit.ipynb`). **Must merge before:** Step 6 (both edit
`src/e2egate/audit/` and `tests/test_data_audit_notebook.py`).

**Owns:** `src/e2egate/audit/{images,loading,labels,kinematics,mining,resampling,integrity,
tagging,display}.py`, `src/e2egate/data/disclosure.py`, the audit tests,
`tests/test_data_audit_notebook.py`, code cells of `notebooks/01_data_audit.ipynb`,
`.gitignore`, `scripts/pre-commit`, `scripts/strip_frame_outputs.py`, and this plan file
(the local-path line in "Environment notes" only).

**Context brief.** PR #4's python and security reviews (2026-12-01) found no data leak and
no CRITICAL issue, but these must be fixed. This is NOT behaviour-preserving: some numbers
change, so the lead re-runs the notebook on real data, regenerates
`docs/data_audit_findings.md`, and states every changed number in the PR.

**Tasks (tests first for each)**
1. HIGH: `images.full_resolution_levels` keeps every full-size frame in memory; compute
   mean and saturated share per frame inside the loop.
2. HIGH: `images.profile_images` counts a scenario twice when two of its own cameras have
   identical bytes; use `len(set(positions)) > 1`. Test: identical frames in one scenario
   are not a duplicate group.
3. HIGH (disclosure): `tagging.bucket_tables` must pass a Total row so secondary
   suppression runs; the section 6 note must not print the max/min ratio next to a hidden
   minimum; `disclosure.share_text`/`mask_share_text` must also hide a share whose
   complement (total minus count) is under `MIN_COUNT`. Extend the findings-doc test to
   prose (bare small counts in sentences, e.g. "range 1 to 12" over shards).
4. MEDIUM (decide and document in the PR): `kinematics` future slices start one or two
   entries early (they include the step across t = 0); slice from the first purely future
   entry or document the inclusion. NaN scenarios silently become "straight / steady";
   label them "unknown (missing data)".
5. MEDIUM: `labels.rater_agreement` - exclude tied-score scenarios from `top_is_closest`;
   compare over steps common to all three raters; guard all-NaN rows. `truncated_mask`
   must not count a missing rater (`rat_len == 0`) as truncated.
6. MEDIUM robustness: `loading` sorted `iterdir()` for seeded JPEGs; clear errors for
   empty paths/no raters; `full_read_milliseconds` divides by ids actually read;
   `images.frame_path` raises FileNotFoundError; `mining` uses
   `scipy.spatial.distance.cdist` and bounds-checks `knn_neighbors`; `resampling` drops
   NaN in the bootstrap and handles constant values in the ICC; Pillow `fromarray` without
   the deprecated mode argument; `display` uses the configured raw dir in its footnote;
   notebook text computed instead of hard-coded ("479 scenarios", "three most common").
7. Security hardening: `.gitignore` adds `.ipynb_checkpoints/`, `*.npz`, `*.npy`,
   `*.parquet`, `*.jpg`, `*.jpeg`, `.env*`, `*.pem`, `.claude/worktrees/`;
   `scripts/pre-commit` handles file names with spaces (`git diff -z` + `while read -d ''`),
   includes copies (`--diff-filter=ACMR`), and runs with `sys.executable`-equivalent
   python; an output-side test fails on any `image/jpeg` output and on image outputs in
   cells that reference frame loaders; replace the `/home/<user>/...` path in this plan
   with `<wsl-clone>/data/`; extend the path/ID leak scan to `docs/` and `plans/`.
8. LOW: drop redundant `np.angle(np.exp(...))` around `arctan2`; strict zips in plots
   where the pick count must match; tighten weak tests (bootstrap width margin, no-op
   `+= 0.0`, fault-injection tests assert all other checks stay zero).

**Verify:** `python -m pytest -q` green; `uvx ruff@0.17.6` clean; synthetic dump/compare
run and every difference explained in the PR; lead: real-data run, findings doc
regenerated and diffed, every changed number listed in the PR.
**Exit:** above; no HIGH finding left open. **Rollback:** close the PR.

**Decided by the user 2026-12-01: keep** the four anonymous example trajectories (01,
cell 13) and the six examples (03). They carry no identifiers; do not remove them.

---

## Step 7. Integration and final review (lead, Opus)

**Tasks**
1. For steps that clear notebook outputs (3a.2, 3b, 6): re-execute the notebook on the
   real cache in WSL from a throwaway copy of the PR branch, strip frames, diff against
   the real outputs on `main` (or, for 3b, check the decision against `make gate`), and
   commit the real outputs to the PR branch before the user merges.
2. After each wave merges, pull `main`, run `python -m pytest -q` and
   `uvx ruff@0.17.6 check` on everything touched so far.
3. CI follow-ups: install `.[dev,api]` once Step 4 is merged; widen the lint list to
   `tests/` (after Step 1), `src/e2egate/results/` (after 3a.2) and `src/e2egate/api/`
   (after 4).
4. `verification-loop` skill on `main`; `code-reviewer`, `security-reviewer`,
   `mle-reviewer` on the combined diff since Step 0; fix CRITICAL/HIGH.
5. README: final layout, how to run the API, CI badge.
6. Update this plan's status table and Review log.

**Exit:** all PRs merged by the user, CI green on `main`, real-data diffs identical,
no CRITICAL/HIGH review findings open.

---

## Status

| Step | State | Branch / PR | Notes |
|---|---|---|---|
| 0 | done | PR #4 | reviews: no leak, no CRITICAL; findings moved to Step 0b |
| 0b | done | PR #12 | |
| 0c, 0d | done | PRs #14, #15 | inserted: further small-cell fixes |
| 1 | done | PR #7 | |
| 2 | done | PR #6 | |
| 3a.1 | done | PR #9 | |
| 3a.2 | done | PR #11 | |
| 3b | done | PR #13 | |
| 4 | done | PR #10 | |
| 5 | done | PR #5 | |
| 6 | done | PR #16 | real-data outputs identical |
| 7 | done | PR #17 | see the Review log |

### Deferred from the Step 7 reviews

- Provenance: done for new runs (`docs/reproducibility.md`). The July run stays unreplayable; the committed
  notebooks do not print a record yet.
- Parse failures: classified (`docs/parse_failures.md`) and the keep-first-five repair compared through the gate
  (`docs/keep_first_five_results.md`, exploratory). Still open: why many answers repeat one point, and testing a
  prompt or constrained-decoding fix on data not already used to choose it.
- Latency and memory comparison of bf16 and int4.
- Statistics: justify or change the multiplicity rule for PASS; resample the empirical differences in the
  false-PASS simulation; shard-level resampling; mask early-stopping rater paths in the geometry features.
- Low severity: `/power` with power below alpha/2; mixed model ids in `/gate`; unrecognised API environment
  values; unranked top rater in `labels`; box whiskers for buckets under 20; unpinned CI actions; gate config
  range checks.
- Public git history still holds the earlier routing and parse-failure figures (repository owner's decision).

## Plan mutation protocol

- **Split** a step that grows past one reviewable PR (as already done for 3a); update the
  graph, ownership table and Status.
- **Insert** a step when a subagent reports a file outside its "Owns" list: the lead
  decides whether it is a new step or folds into an existing one.
- **Skip/abandon**: mark in Status with the reason; close the branch/PR.
- **Reorder**: only if file ownership stays disjoint within each wave.
- Every mutation gets a line in the Review log with date and reason.

## Review log

- 2026-12-01 v1 drafted by the lead.
- 2026-12-01 v2: adversarial review (Opus `planner` agent, verdict "ready after fixes")
  applied. CRITICAL: Step 2 now cites exact source strings and allows one counted value;
  Step 4 `/power` takes `n`, names `alpha_corrected`, returns null + `achievable` for
  non-finite results. HIGH: Step 4 config loading, cluster enum, generic errors, 1,000-row
  cap, `importorskip`, `pytest-cov` in the `api` extra; rule 12 (notebook outputs: never
  commit synthetic outputs into a real-output notebook, lead commits real outputs); Step
  3a split into 3a.1/3a.2 with conditional reuse. MEDIUM: Step 6 figure closing and no
  double display; ruff pinned to 0.17.6 everywhere; shared `scripts/dev/notebook_outputs.py`
  with named masks (Step 0); Step 3b compares with the `run_gate.py` output. LOW: Step 1
  reports before/after counts; Step 2 glossary wording.
- 2026-12-01 user approved v2 (including Step 5 CI and the Step 0 commit); decided: no
  `Co-Authored-By` trailer on commits (rule 10 updated).
- 2026-12-01 Step 0 merged (PR #4, 7809906). Insert: Step 0b (PR #4 review fixes),
  after Step 2 and before Step 6; Step 6 now depends on 0b. Wave 1 launched. Isolation
  note: the Agent tool's built-in worktree isolation refused to start (it compared the
  lowercase `c:\` session path with git's `C:/` path); worktrees are created by the lead
  under `../e2e-wt/<step>` and agents are told to work only there.
- 2026-12-04 Step 7: CI runs the API tests and lints results, api, notebooks and tests. Combined
  code, security and ML engineering reviews: fixed the small-count leaks in two results figures,
  non-finite scores softening a verdict, the partial-staging hole in the pre-commit hook, a config
  validation gap, several captions, and documents that still quoted the July run. Remaining items are
  listed under Status.
- 2026-12-04 Step 7 merged (PR #17); merged branches and worktrees removed. Follow-up: parse failures
  classified from the saved predictions; the parser and the verdict are unchanged.
- 2026-12-04 Follow-up: keep-first-five rule committed before scoring, then run. Overall changes sign and passes;
  the recommendation stays HOLD. Strict parser and result of record unchanged.
- 2026-12-04 Follow-up: run records, pinned model snapshot and version constraints added; published run recorded
  after the fact and 40 scenarios per model replayed identically.
- 2026-12-04 Follow-up: README and writeup lead with a one-screen result; the writeup's detailed paragraphs moved
  to `docs/results_detail.md`.
