# PLAN.md - `e2e-regression-gate`

**A regression benchmarking harness for end-to-end driving models, modeled on the evaluation infrastructure of Waymo's DUE ML Core org.**

This project is not a driving model. It is the gate that decides whether a driving model is allowed to ship: given a champion model's per-scenario scores and a candidate model's scores on the same held-out long-tail scenarios, it renders a statistically defensible PASS / FAIL / INCONCLUSIVE verdict per scenario bucket, plus an overall ship/no-ship recommendation a human reviewer can act on. The driving models exist only to give the gate something to gate.

**In plain English (this framing opens the README):** Self-driving companies constantly build new versions of their driving software. A new version can look better on average while being worse in exactly the rare situations that matter (construction zones, a pedestrian stepping out from behind a truck, an aggressive cut-in), because rare situations barely move an average. This project builds the examiner, not the driver: it makes two versions of driving software take the same test (hundreds of genuinely difficult real driving moments, each pre-graded by expert human judges), sorts the results by situation type, and for each type renders an honest verdict: pass (provably no worse), fail (provably worse), or not enough evidence to tell, which for rare situations is often the truthful answer. The output is a one-page report a decision-maker can act on. It is the clinical trial, not the drug: invisible from outside the industry, but nothing ships without it.

*Phase 0 research completed 2026-07-04. All facts below verified via web sources on that date.*

---

## 1. Verified facts the design rests on

**Dataset: WOD-E2E** ([arXiv 2510.26125](https://arxiv.org/abs/2510.26125), CVPR 2026; [dataset page](https://waymo.com/open/data/e2e/)):
- 4,021 segments of 20s each (about 12h), curated long-tail scenarios (under 0.03% frequency in normal driving). Splits: **2,037 train / 479 val / 1,505 test**.
- 8 cameras (360-degree) at 10Hz; high-level routing command (`GO_STRAIGHT`, `GO_LEFT`, `GO_RIGHT`); ego history (past trajectory, velocity, acceleration). Task: predict the 5s future trajectory in the ego frame.
- **The val split ships rater preference labels** (3 rater-specified trajectories per scenario, each scored 0-10 by expert raters) **and scenario tags**. Test labels are hidden (challenge server only). Therefore **our held-out eval set is the 479-scenario val split**: it is the only split where RFS is locally computable.
- **11 scenario clusters defined by the dataset itself**: Construction, Intersection, Pedestrians, Cyclists, Multi-Lane Maneuvers, Single-Lane Maneuvers, Cut-ins, Foreign Object Debris, Special Vehicles, Spotlight, Others. Distribution is non-uniform (Intersection, Foreign Object Debris, Pedestrians largest). This is the long-tail bucket taxonomy, read from data rather than invented.
- **RFS (Rater Feedback Score)**: the predicted trajectory is compared against each of the 3 rater trajectories at horizons $t \in \{3\text{s}, 5\text{s}\}$ using speed-scaled trust regions. Base thresholds: $\bar{\tau}_{lat} = 1.0$ m, $\bar{\tau}_{lng} = 4.0$ m at 3s; $\bar{\tau}_{lat} = 1.8$ m, $\bar{\tau}_{lng} = 7.2$ m at 5s (scaled by initial speed; exact scaling taken from the official implementation). The per-rater, per-horizon score is

$$S_{k,t} = s_k \cdot 0.1^{\max\left(\max\left(\frac{\Delta_{lng}}{\tau_{lng}},\ \frac{\Delta_{lat}}{\tau_{lat}}\right) - 1,\ 0\right)}$$

  where $s_k$ is rater $k$'s 0-10 score and $\Delta$ are the prediction's deviations from that rater trajectory. The final score is

$$\mathrm{RFS} = \max\left(4,\ \frac{1}{2} \sum_{t \in \{3s, 5s\}} \max_{k \in \{1,2,3\}} S_{k,t}\right)$$

  so RFS lives in $[4, 10]$, flat inside the trust region and decaying exponentially outside, with a hard floor. Reference points: Waymo expert ground truth approx. 8.12+, NaiveEMMA baseline 7.14, 2025 challenge leaderboard 7.5-7.99.
- **Official RFS implementation released** (April 2025) in [waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset) (Apache-2.0 code) with a Colab tutorial. Pip package `waymo-open-dataset-tf-2-12-0` v1.6.7: **Linux-only wheels, Python 3.10**.

**License** ([waymo.com/open/terms](https://waymo.com/open/terms/)); the dataset is **not** open source:
- Non-commercial purposes only: "research, teaching, scientific publication and personal experimentation." Benchmarking for research publication is explicitly allowed.
- Redistribution of the data only to registered users; **no data, images, or frames may be committed to the public repo**. "De minimis" extracts are allowed in research publications; we will still keep all camera imagery out of the repo and report, publishing only aggregate scores and charts.
- Trained-model publication is allowed with notices; we redistribute no weights (download scripts pull from original hosts).
- Required attribution: "This work was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use" -- goes in README and writeup.
- **FLAG (user action required)**: access requires manual registration at waymo.com/open with a Google account. You must do this; there is no workaround.
- **FLAG (gray zone)**: a portfolio project used in a job search is "personal experimentation / research" in spirit and publishes only benchmark aggregates, but it is not a court-tested category. Mitigations: code-only repo, no data or weight redistribution, attribution, a non-commercial statement in the README. For certainty, Waymo offers a commercial licensing contact (open-dataset@waymo.com). Proceeding on the research / personal-experimentation basis unless you object.

**Poutine** ([arXiv 2506.11234](https://arxiv.org/abs/2506.11234), Rowe et al., Mila): verified, and **not runnable as published**:
- Qwen2.5-VL-3B-Instruct base, zero architectural additions. Inputs: 3 front cameras (max 512x512), 4s ego history at 4Hz, routing command. Output: 5 waypoints at 1Hz as text `[x1,y1], ..., [x5,y5]`, cubic-spline upsampled.
- Recipe: vision-language-trajectory next-token pretraining on 83h CoVLA + 11h WOD-E2E ("Poutine-Base"), then GRPO on fewer than 500 preference-labeled val frames with reward = normalized RFS + format bonus. Val RFS 8.12; test RFS 7.99 (1st place, 2025 Waymo challenge). Compute: 4x A100 for tens of hours per stage.
- **No public code or checkpoint** (nothing in the paper, nothing on HuggingFace as of 2026-07-04).

**Candidate fallback decision (per project brief, option b)**: the closest publicly available Poutine-class checkpoint is **AutoVLA** ([github.com/ucla-mobility/AutoVLA](https://github.com/ucla-mobility/AutoVLA), NeurIPS 2025): same base VLM (Qwen2.5-VL-3B-Instruct), trajectory-as-tokens output, RL fine-tuning stage, evaluated on WOD-E2E (top "Spotlight"-bucket RFS in the 2025 challenge), WOD-E2E preprocessing scripts in-repo, public checkpoint at HF `Zewei-Zhou/AutoVLA`, Academic Software License (research-only; compatible with this project). **Plan B** if the AutoVLA checkpoint turns out not to be WOD-E2E-tuned or is unusable: zero/few-shot prompted **Qwen2.5-VL-3B-Instruct** (the literal Poutine base model, Apache-2.0). The writeup will state explicitly: Poutine itself is not public; we evaluate the closest public proxy, and why.

**Hardware/runtime reality check**: Qwen2.5-VL-3B in bf16 needs about 7-8GB VRAM, fitting the RTX 5080 (16GB) with headroom for vision tokens; NF4-quantized needs about 3GB. 479 scenarios at 2-5s per inference is well under an hour per model run. The RTX 5080 is Blackwell (sm_120): requires torch >= 2.7 / CUDA 12.8 wheels, which are available and stable by mid-2026, including in WSL2.

## 2. Decision log

| # | Decision | Choice | Why |
|---|---|---|---|
| D1 | Disk budget | **<= 60GB peak, stream-and-distill** (user-confirmed) | Raw val split est. 100-250GB; models need only about 3 front cameras near the decision timestamp. Download in shard batches, distill a ~5GB eval cache, delete raws. |
| D2 | Runtime | **WSL2 (Ubuntu) + CUDA, Python 3.10** (user-confirmed) | Waymo tooling is Linux-only; the official RFS code becomes our scoring oracle. |
| D3 | Held-out eval set | **All 479 val scenarios** (no subsetting) | Only rater-labeled split; per-bucket n is already small, so subsetting would gut statistical power. Disk handled by D1; VRAM unaffected (inference is per-scenario). |
| D4 | Candidate model | **AutoVLA checkpoint; Qwen2.5-VL-3B zero-shot as Plan B** | Poutine is not public (verified). AutoVLA = same base VLM, public, WOD-E2E-evaluated. |
| D5 | The gate demo | **champion vs. quantized champion** (see Section 5) | A gate needs a realistic regression to catch. INT4 quantization is exactly the latency optimization a real infra team would gate, and the overall mean typically hides its long-tail damage. |
| D6 | Two Python envs | `env-data` (TF + waymo pkg) and `env-model` (torch stack) | TF and torch pin conflicting deps; artifacts flow between them as parquet/JSON files, never in-process. |
| D7 | Repo demo path | **Synthetic-fixture demo committed** | `make demo` runs the full gate + report on synthetic predictions so reviewers can run the harness without Waymo registration. The real-data path is `make gate` after registration. |
| D8 | Text conventions | **ASCII-only repo; all math in KaTeX** (user-mandated) | Every markdown and code file must contain only ASCII characters (no em-dashes, no Unicode symbols, no curly quotes). All mathematical notation uses KaTeX, inline `$...$` or display `$$...$$` (GitHub renders both). Enforced by `tests/test_ascii.py`, which walks tracked text files and fails the suite on any non-ASCII byte. |
| D9 | Causal framing | **Potential-outcomes / crossover A/B design, plus an A/A placebo arm** (user-requested) | The gate is formalized as a within-scenario crossover experiment; adds a fourth (placebo) inference run, a fixed-effects equivalence, covariate-adjusted robustness estimates, and a DAG. See Section 6.0. |

## 3. Repo structure

```
e2e-regression-gate/
|-- README.md                  # product framing, quickstart (demo + real), license notices
|-- PLAN.md                    # this file
|-- LICENSE                    # Apache-2.0 (our code only; data/weights explicitly excluded)
|-- pyproject.toml             # uv-managed; extras: [data] tf+waymo-open-dataset, [model] torch stack
|-- Makefile                   # demo | data | predict | score | gate | report | test
|-- .gitignore                 # data/, weights/, caches, raw predictions
|-- configs/
|   |-- gate.yaml              # alpha, delta, n_min, bucket policy, safety-critical bucket list
|   `-- models/*.yaml          # kinematic, autovla_bf16, autovla_bf16_rep (A/A), autovla_int4, qwen_zs
|-- scripts/
|   |-- download_data.sh       # gcloud auth check -> batched shard rsync (streaming mode)
|   |-- download_weights.sh    # HF pulls: AutoVLA + Qwen2.5-VL-3B (no weights in repo)
|   `-- distill_cache.py       # raw shards -> eval cache; deletes raws as it goes (D1)
|-- src/e2egate/
|   |-- data/                  # index.py, taxonomy.py, cache.py, datacard.py
|   |-- models/                # schema.py, kinematic.py, autovla.py, qwen_zeroshot.py, runner.py
|   |-- eval/                  # rfs_official.py (oracle wrapper), rfs.py (numpy reimpl), buckets.py
|   |-- gate/                  # stats.py, decisions.py, power.py, adjust.py (covariate adjustment)
|   `-- report/                # render.py, plots.py, templates/
|-- tests/
|   |-- test_ascii.py          # D8 enforcement: no non-ASCII byte in any tracked text file
|   |-- test_rfs.py            # numpy-vs-official cross-check on real + adversarial cases
|   |-- test_gate_stats.py     # calibration/coverage/correction tests (Section 6.7)
|   |-- test_buckets.py, test_schema.py
|   `-- fixtures/              # synthetic predictions + golden gate outputs
|-- docs/
|   |-- data_card.md           # Phase 1 deliverable (includes the DAG)
|   |-- writeup.md             # Phase 4: blog-length, incl. hiring-manager pushback section
|   `-- decisions/             # short ADRs as they happen
`-- examples/demo_report/      # committed sample report built from synthetic fixtures
```

Everything >= 50MB (raw data, cache, weights, raw prediction files) is gitignored and reproducible via `scripts/`.

## 4. Phase 1 - Data pipeline (data-agent)

**Prerequisite (user, manual, ~10 min)**: register at waymo.com/open (Google account), accept the license, run `gcloud auth login` inside WSL2. Also: WSL2 + Ubuntu installed with >= 60GB free in the VHD. Exact setup commands will be provided.

1. **Streamed ingest** (`download_data.sh` + `distill_cache.py`): list val-split shards in the GCS bucket, download in <= 20GB batches, parse `end_to_end_driving_data.proto` records, write the per-scenario cache, delete the raw batch. Peak disk about 25GB in practice; hard cap 60GB.
2. **Eval cache schema** (~5GB total): per scenario: front-3 camera JPEGs at the decision timestamp (plus the past 1s trail for models that want it), ego history (4s at 4Hz), routing command, ground-truth future 5s trajectory, the 3 rater trajectories + rater scores, scenario cluster tag, scenario ID. Plus `index.parquet` (one row per scenario: id, tag, ego speed at $t=0$, routing command, label-presence flags, shard provenance). The covariate columns (speed, command) feed Section 6.3.
3. **Taxonomy** (`taxonomy.py`): read cluster tags from the data; emit per-bucket counts. Buckets are exactly the dataset's 11 clusters; no invented taxonomy. Report observed $n_k$ per bucket (expected: largest buckets 60-120, smallest possibly under 20); these observed counts feed the power analysis in Section 6.4.
4. **Splits and leakage policy**: we do no training, so classic train/eval leakage is absent by construction. What still matters, documented in the data card: (a) eval = all 479 val scenarios, scenario-disjoint from anything used to build prompts; (b) any few-shot exemplars for the Plan-B prompted model come from the train split only; (c) contamination caveat: published models (Poutine, likely AutoVLA) touched val during their own development (Poutine's GRPO used fewer than 500 val frames), so absolute RFS on val is optimistic for them. This does **not** affect the champion-vs-quantized-candidate gate, because both variants share any contamination (see the DAG in Section 6.0). Stated honestly in the data card and writeup.
5. **Data card** (`docs/data_card.md`): what is in the cache, per-bucket counts, decision-timestamp definition (from the proto and tutorial), coordinate conventions, known quirks, license posture, and the identification DAG.

**Definition of done**: cache present for 479/479 scenarios (or documented exclusions), index validates against a schema, taxonomy counts table produced, data card written, raws deleted, peak-disk receipt logged.

## 5. Phase 2 - Models (model-agent)

Four prediction runs, one shared schema. The models are deliberately boring; the harness is the product.

| Run | Role | What it is | VRAM |
|---|---|---|---|
| `kinematic` | Floor baseline | Constant velocity + yaw-rate rollout from ego history, 5s at 4Hz. Zero learned parameters, CPU-only. A real gate keeps a physics floor as a sanity anchor. | 0 |
| `autovla_bf16` | **Champion** ("currently shipped") | AutoVLA checkpoint, bf16; front cameras + ego history + routing -> waypoint text -> parsed trajectory. | ~8GB |
| `autovla_bf16_rep` | **Placebo arm (A/A)** | The champion run repeated with a different random seed. If decoding is stochastic, this measures the model's own sampling-noise floor; if decoding is greedy (deterministic), it must reproduce bit-identical outputs and becomes a pipeline-determinism check. Either outcome is reported. | ~8GB |
| `autovla_int4` | **Candidate** ("proposed latency optimization") | Same checkpoint, NF4/INT4-quantized. The gate's actual subject: does quantization regress long-tail buckets even when the overall mean looks fine? | ~3GB |

- **Prediction schema** (`schema.py`, parquet): `scenario_id, model_id, model_config_hash, seed, waypoints (5s at 4Hz, ego frame), inference_ms, failure_flag, raw_text`. Malformed VLM outputs are recorded as failures and scored (they earn the RFS floor), not silently dropped; a gate that drops failures is lying, and differential failure rates are themselves a selection effect the report must show (Section 6.0).
- Batch size 1, sequential; all runs fit 16GB with margin; each full 479-scenario run is budgeted at under 1h. The kinematic baseline runs on CPU concurrently.
- Phase-2 entry checks: verify AutoVLA checkpoint provenance (WOD-E2E-tuned?) and license terms; if either check fails, Plan B (`qwen_zs`: zero/few-shot Qwen2.5-VL-3B-Instruct with a Poutine-style prompt) becomes the champion and the quantized variant of it becomes the candidate. The gate is unaffected; it consumes prediction files, not models.
- If Blackwell quantization tooling misbehaves (risk R5): the fallback regression axis is input degradation (front-center camera only, or 256x256 downsampling); same demo story, zero exotic dependencies.

**Definition of done**: four valid prediction parquets covering 479 scenarios each, failure rates reported, inference-time table, config hashes and seeds recorded.

## 6. Phase 3 - RFS scoring + the regression gate (eval-stats-agent) - the core

### 6.0 Causal framing and identification

The gate is a **within-scenario crossover experiment**, analyzed in the potential-outcomes framework. Unit = scenario $i$; treatment $D \in \{0, 1\}$ = model version (0 = champion, 1 = candidate); outcome $Y$ = RFS. Because we run **both** models on **every** scenario, both potential outcomes $Y_i(0), Y_i(1)$ are observed, and the unit-level treatment effect

$$d_i = Y_i(1) - Y_i(0)$$

is directly observed for all 479 units. The estimands are the average treatment effect $\mathrm{ATE} = \mathbb{E}[d_i]$ (the "Overall" gate row) and the conditional average treatment effects per bucket, $\mathrm{CATE}_k = \mathbb{E}[d_i \mid B_i = k]$ (the per-bucket rows). There is no selection into treatment and no confounding of assignment: assignment is deterministic and universal.

**Fixed-effects equivalence.** Stacking both arms gives a two-period panel; the paired estimator is exactly the scenario fixed-effects regression

$$Y_{im} = \alpha_i + \tau D_m + \varepsilon_{im}, \qquad \hat{\tau}_{FE} = \bar{d}$$

where the scenario fixed effect $\alpha_i$ (latent difficulty: location, weather, actors) is absorbed by first-differencing. This is why pairing is not a convenience but an identification strategy: difficulty is the dominant variance source and it cancels exactly. The report quantifies the payoff (paired vs. unpaired variance). Connection to differences-in-differences: this is within-unit differencing with the counterfactual observed, so no control group and no parallel-trends assumption is needed at all.

**DAG** (rendered in the data card and writeup):

```mermaid
graph LR
  D[Model version D] --> T[Predicted trajectory]
  S[Scenario] --> X[Cameras + ego state]
  X --> T
  S --> L[Rater labels]
  T --> Y[RFS]
  L --> Y
  S -. latent difficulty .-> Y
  C[Val exposure during model development] -.-> D
```

Pairing conditions on $S$ (each scenario is its own control), closing the back-door influence of $S$ on $Y$ (via latent difficulty and rater labels) that would bias any comparison made across different scenario sets. The contamination path $C \rightarrow D$ inflates *absolute* scores of published models (they saw val during development) but is shared by both arms of the quantization comparison, so it cancels in $d_i$; it does **not** cancel for absolute claims like "AutoVLA beats the kinematic floor by 2 points," which the report flags accordingly.

**Method mapping** (user's causal-inference toolkit; this table also appears in the writeup):

| Method | Used? | Where / why not |
|---|---|---|
| Treatment effects (potential outcomes) | **Yes, core** | $d_i$ observed per unit; ATE and per-bucket CATEs are the gate's estimands. |
| A/B testing | **Yes, core** | Within-unit crossover A/B; non-inferiority margin; family-wise error control; A/A placebo run (Section 6.5). |
| Fixed effects | **Yes** | Scenario FE absorbed by pairing; equivalence stated and tested above. |
| Regression | **Yes** | FE-equivalent estimator; covariate-adjusted (CUPED-style) robustness estimator (Section 6.3). |
| Causal diagrams (DAG) | **Yes** | Identification argument + contamination back-door, in data card and writeup. |
| Simulation | **Yes** | Monte Carlo type-I calibration, bootstrap coverage checks, power/MDE curves, synthetic oracle study (Section 6.7). |
| Matching | No | No selection into treatment: every unit receives both arms, so there is nothing to match on. The nearest real concern is differential parse-failure rates (missingness), handled by scoring failures at the floor rather than dropping them. |
| Differences-in-differences | No | Degenerate here: within-unit differencing with an observed counterfactual needs no control group and no parallel-trends assumption. Stated as the connection, not claimed as the method. |
| Event studies | No | No adoption timeline or staggered rollout. The RFS-by-horizon (3s vs 5s) effect plot is superficially similar but is not an event study and will not be labeled one. |
| Instrumental variables | No | Treatment assignment is deterministic and exogenous by design; there is no endogeneity to instrument. Would only arise for observational questions (e.g., "does construction cause low scores?") where scenario tags are endogenous to Waymo's curation; out of scope. |
| Regression discontinuity | No | No threshold-based assignment mechanism. The RFS trust-region boundary is metric structure, not an assignment rule. |

### 6.1 RFS scoring
- **Oracle**: Waymo's official RFS implementation (Apache-2.0), wrapped in `rfs_official.py` inside `env-data`.
- **Ours**: `rfs.py`, a pure-numpy reimplementation of the formulas in Section 1, so the scoring path is dependency-light and unit-testable.
- **Contract**: `test_rfs.py` cross-checks ours against the official implementation on real val scenarios and adversarial synthetics (on-boundary, high-speed scaling, all-outside-trust-region, floor cases). Tolerance $10^{-6}$. If they diverge, the official implementation wins and ours gets fixed. We never ship a metric we cannot reconcile with Waymo's.

### 6.2 Gate statistics: estimation and testing
Per group $k$ (each of the 11 buckets, plus Overall) with $n_k \ge n_{min} = 5$:

- **Effect estimate**: mean paired difference $\bar{d}_k$, with the median as a robustness companion.
- **Interval**: **BCa bootstrap CI** on $\bar{d}_k$ (10,000 resamples). Bootstrap because RFS is bounded in $[4, 10]$ and lumpy (mass at the floor and at 10) and $n_k$ is small; t-intervals are indefensible here; BCa corrects bias and skew.
- **Test**: one-sided **exact sign-flip permutation test** of $H_0: \mu_{d,k} \ge 0$ against $H_1: \mu_{d,k} < 0$ (regression). With sign-flip vectors $\epsilon \in \{-1, +1\}^{n_k}$:

$$p_k = 2^{-n_k} \sum_{\epsilon} \mathbf{1}\left[\overline{\epsilon d} \le \bar{d}_k^{obs}\right]$$

  computed by full enumeration for $n_k \le 14$ (at most $2^{14} = 16384$ patterns) and by 20,000 Monte Carlo draws otherwise. Distribution-free, valid at small $n$, and unbothered by the heavy ties the RFS floor creates (where Wilcoxon needs tie corrections). Wilcoxon signed-rank is reported as a secondary check.
- **Multiplicity**: the decision family is {Overall} plus the gated buckets, $m$ groups total. Decisions use **Bonferroni-adjusted simultaneous CIs** (each at level $1 - \alpha/m$, $\alpha = 0.05$); the p-value table additionally reports **Holm-adjusted** p-values. Bonferroni for decisions because it yields valid simultaneous intervals (Holm does not), and a ship gate should be conservative about declaring safety.
- **Non-inferiority margin**: $\delta = 0.25$ RFS points (2.5% of scale), the smallest difference treated as product-meaningful. Configurable; the report includes a sensitivity row at $\delta \in \{0.1, 0.25, 0.5\}$.

**Decision rule (three-zone, per group):**
- **PASS** if the CI lies entirely above $-\delta$ (candidate proven not-worse-than-margin). If the CI also lies entirely below 0, annotate: "statistically detectable regression, smaller than margin."
- **FAIL** if the CI lies entirely below $-\delta$ (candidate proven worse by more than the margin).
- **INCONCLUSIVE** otherwise (the CI straddles $-\delta$; regression can be neither ruled in nor ruled out).
- $n_k < 5$: **NO-TEST**, descriptives only. The gate refuses to pretend.

**Ship recommendation policy** (config-driven, deterministic): NO-SHIP if Overall or any bucket FAILs; SHIP if Overall PASSes, no bucket FAILs, and all configured safety-critical buckets (default: Construction, Pedestrians, Cyclists, Cut-ins) PASS; otherwise HOLD, listing the blocking INCONCLUSIVE buckets and the sample size needed to resolve them.

**Plain-English paragraph (the one the eval-stats-agent must be able to give):** For every scenario, we score both models and take the difference; because both models saw the exact same scenarios, each difference directly measures which model drove that scenario better. Within each long-tail bucket we ask two questions. First, how big is the average difference? We answer with a bias-corrected bootstrap confidence interval, which stays honest for small, skewed samples. Second, could a difference this negative arise by chance if the models were equally good? We answer by flipping the signs of the differences every possible way and seeing how extreme our result is; this is an exact test with no distributional assumptions. Because we check twelve groups at once, we widen the intervals (Bonferroni) so the whole family of verdicts is trustworthy simultaneously. A bucket PASSes only when its interval excludes a regression bigger than a quarter of an RFS point, FAILs only when its interval proves such a regression, and otherwise the gate says INCONCLUSIVE, which for rare buckets with a handful of scenarios is the truthful answer.

### 6.3 Variance reduction and robustness (regression adjustment)
Secondary estimator: regress the observed unit-level effects on centered, pre-treatment scenario covariates,

$$d_i = \mu_k + \beta^\top (x_i - \bar{x}) + \varepsilon_i$$

with $x_i$ = initial ego speed and routing command (one-hot); within buckets these are the covariates confirmed available in the index (Section 4.2). This is the CUPED / regression-adjustment idea from industry A/B practice: covariates are exogenous to the treatment (fixed scenario properties), so adjustment cannot bias $\hat{\mu}_k$ but shrinks its variance when covariates are prognostic. Reported alongside the primary (unadjusted) estimate with HC3 robust standard errors; disagreements between the two are surfaced, not averaged away. The champion's own score is deliberately **not** used as a covariate (it is an outcome of the control arm, not pre-treatment, and would induce regression-to-the-mean bias).

### 6.4 Power honesty
Per group: the **minimum detectable effect**, i.e. the smallest true mean regression the corrected test detects with 80% power at the observed $n_k$ and empirical spread $\hat{\sigma}_k$,

$$\mathrm{MDE}_k = \min\left\{\Delta > 0 : \mathrm{Power}\left(\Delta;\ n_k, \hat{\sigma}_k, \alpha/m\right) \ge 0.8\right\}$$

estimated by simulation from the empirical $d$ distribution (normal-approximation cross-check). Groups where $\mathrm{MDE}_k > 2\delta$ are labeled **structurally underpowered**, with the inverted answer reported: the approximate $n^*$ such that $\mathrm{Power}(\delta; n^*, \hat{\sigma}_k, \alpha/m) \ge 0.8$, i.e. "about $n^*$ scenarios of this type are required to certify $\delta$-non-inferiority here." Expect this to fire for the rarest clusters; that is a headline finding about long-tail evaluation, not an embarrassment to hide.

### 6.5 A/A placebo gate
Before the real comparison, the full gate runs on `autovla_bf16` vs `autovla_bf16_rep` (identical model, different seed), where the true effect is zero by construction. Expected outcome: no FAILs, and roughly the nominal false-positive behavior of the corrected tests. Any bucket that "fails" the placebo exposes miscalibration (or, under stochastic decoding, quantifies the sampling-noise floor that real effects must clear). If decoding is greedy and outputs are bit-identical, the placebo degenerates into a pipeline-determinism check and the noise floor is zero by construction; whichever branch occurs is reported. This is the causal-inference placebo-test discipline (and industry A/A testing) applied to the gate itself, and it directly answers self-critique item 7 in Section 7.

### 6.6 Known statistical limitations (stated, not hidden)
- The sign-flip permutation test's null is symmetry of $d$ around 0 (exchangeability), slightly stronger than "means equal"; standard, and stated in the writeup.
- One shared eval set across all comparisons: verdicts are correlated across buckets and with Overall; Bonferroni remains valid (conservative) under dependence.
- Scenarios within a bucket are treated as independent draws; real long-tail data clusters by geography, weather, and time, so bucket CIs are somewhat optimistic. Acknowledged in the writeup (self-critique item 3).
- Open-loop RFS is not closed-loop driving quality; a real gate adds closed-loop simulation. Out of scope, said plainly.

### 6.7 Unit tests for the statistics (blocking; reviewed hardest)
1. **Type-I calibration**: simulate null worlds (true $d$ symmetric around 0, RFS-like lumpy marginals); corrected FAIL rate must be $\le \alpha$ within Monte Carlo tolerance.
2. **CI coverage**: BCa empirical coverage vs nominal on bounded, skewed synthetics across $n \in \{5, 8, 15, 40, 120\}$.
3. **Exactness**: enumerated permutation $p$ equals the Monte Carlo $p$ within tolerance on identical data; enumeration count is exactly $2^n$.
4. **Correction correctness**: Holm output matches the `statsmodels` reference; Bonferroni CI level plumbing verified end-to-end.
5. **Decision-zone truth table**: synthetic CIs placed on each side of $\{0, -\delta\}$ produce the exact expected PASS/FAIL/INCONCLUSIVE/annotation outcomes.
6. **Adjustment sanity**: on synthetic data with prognostic covariates, the adjusted estimator is unbiased under the null and has lower variance than the unadjusted one; with pure-noise covariates it does not manufacture significance.
7. **Placebo/A-A**: gate run on identical prediction files yields all-PASS with degenerate zero intervals and never a FAIL; gate on seed-jittered synthetic replicates stays within nominal false-positive rates.
8. **Degenerate inputs**: all-zero $d$, all-ties, $n = 1$, $n = 4$ (must NO-TEST), single bucket, missing model rows: correct refusals, never a silent verdict.
9. **Golden end-to-end**: frozen synthetic predictions produce a byte-stable gate table (a regression test on the regression gate).

## 7. Phase 4 - Report + writeup (report-agent)

- **Regression report** (markdown + self-contained HTML): verdict banner (SHIP / NO-SHIP / HOLD and why), per-group table ($n_k$, $\bar{d}_k$, CI, verdict, MDE, annotation), forest plot of CIs against the $-\delta$ line, score-distribution shift plots, A/A placebo section (noise floor), unadjusted vs covariate-adjusted comparison, failure-mode table (parse failures per model), $\delta$-sensitivity row, explicit power caveats, and "what would change this verdict" (the $n^*$ numbers). A committed example built from synthetic fixtures lives in `examples/demo_report/`.
- **README**: plain-English framing from the top of this file, 5-minute `make demo` quickstart (no Waymo registration needed), the real-data path, license notices + attribution, ASCII/KaTeX conventions note.
- **Technical writeup** (`docs/writeup.md`, blog-length, hiring-manager audience): why open-loop RFS gating mirrors Waymo's DUE ML Core regression-benchmarking problem; the causal-inference formalization (potential outcomes, DAG, FE equivalence, A/A placebo, and the method-mapping table from Section 6.0, including what was deliberately not used and why); every deviation from a production system (one GPU vs fleet-scale sim, 479 scenarios vs millions of miles, open-loop only, public val as "held-out", proxy candidate instead of Poutine) and why each is the right toy-scale call.
- **Mandatory final section: "What a Waymo hiring manager would push back on."** Adversarial self-critique with teeth, seeded now so it cannot be softened later: (1) $\delta = 0.25$ is asserted, not derived from rater-noise studies; the gate's strictness hangs on an unvalidated constant. (2) Bucket tags are single-label; real scenarios are multi-causal, and a construction-plus-pedestrian scene lands in one bucket arbitrarily, diluting both. (3) Within-bucket independence is assumed; difficulty clusters by location and weather, so bucket CIs are somewhat optimistic. (4) Contamination: published candidates touched val during their own development, so absolute RFS is inflated even though the quantization delta is clean. (5) An underpowered bucket can never FAIL; a candidate could ship damage hiding entirely inside NO-TEST/INCONCLUSIVE buckets; the production answer is targeted scenario mining, not a bigger $\alpha$. (6) An open-loop metric cannot see compounding closed-loop errors. (7) A single inference run per model gives no measurement-noise floor beyond the A/A arm; production would replicate runs. Each item gets: why it is real, what production does instead, and what fixing it here would cost.

## 8. Agent architecture and sequencing

Sub-agents are general-purpose agents launched with narrow written charters (the charter travels in the prompt). **Sequential phases; parallelism only inside a phase.** I (orchestrator) review each phase's definition-of-done artifacts before unblocking the next; charter violations (e.g., data-agent writing stats code) get stopped and re-delegated.

| Agent | Owns | Explicitly forbidden |
|---|---|---|
| data-agent | Section 4: ingest, cache, taxonomy, data card | model code, metric/stats code |
| model-agent | Section 5: four prediction runs, schema, hardware fit | scoring, bucketing, gate logic |
| eval-stats-agent | Section 6: RFS impl + oracle check, causal framing, gate stats, power, stats tests | report prose, data ingest |
| report-agent | Section 7: report renderer, README, writeup | changing metrics/stats to make the story prettier |
| orchestrator (me) | PLAN.md, phase gates, reviews, integration, git hygiene | letting scope creep toward improving the driving model |

Cross-phase contracts (frozen at end of Phase 1): eval-cache schema, prediction parquet schema, scored-results schema. Schema changes after freeze require an ADR in `docs/decisions/`.

## 9. Timeline (3-4 weeks part-time, ~40h)

| Week | Work | Hours |
|---|---|---|
| 1 | Repo scaffold (incl. ASCII test), WSL2 env, user registration, Phase 1 complete (cache + taxonomy + data card + DAG) | ~9 |
| 2 | Phase 2: kinematic + AutoVLA bf16 + A/A replicate + INT4 runs; schema freeze | ~11 |
| 3 | Phase 3: RFS oracle cross-check, causal framing, gate stats + unit tests (the rigor budget lives here) | ~12 |
| 4 | Phase 4: report, README, writeup, self-critique; polish + public repo | ~8 |

## 10. Risks and open questions (ranked)

| # | Risk | Likelihood | Fallback |
|---|---|---|---|
| R1 | AutoVLA checkpoint is not WOD-E2E-tuned, is gated, or its Academic license chafes | Medium | Plan B locked: zero/few-shot Qwen2.5-VL-3B (Poutine's literal base, Apache-2.0). The gate consumes prediction files; nothing downstream changes. |
| R2 | Raw val split much larger than estimated, or shard layout prevents selective download | Medium | Streaming design already assumes the worst case; batch size shrinks; the cost is slower ingest, not more disk. |
| R3 | TF/waymo-pkg vs torch dependency clash | High (why D6 exists) | Two uv envs, file-based handoff. Known-good pattern. |
| R4 | Decision-timestamp or coordinate-frame semantics subtly wrong | Medium | Follow the official tutorial; the RFS oracle cross-check (Section 6.1) catches frame errors loudly (scores collapse). |
| R5 | INT4 tooling flaky on Blackwell/sm_120 | Medium | Regression axis switches to input degradation (camera dropout or resolution); same story, no exotic deps. |
| R6 | Rare buckets so small the gate is mostly INCONCLUSIVE | Near-certain | That is the finding; the power section and $n^*$ estimates make it a feature. No papering over. |
| R7 | License gray zone (portfolio use of non-commercial data) | Low impact if mitigated | Mitigations in Section 1; flagged to user; user may email Waymo for certainty. |
| R8 | Quantized model regresses nowhere (demo has no FAIL to show) | Medium | The report is verdict-agnostic (a defensible all-PASS is a valid demo); the synthetic fixture demo always exercises the FAIL path; an optional second candidate (camera-dropout) almost surely regresses. |
| R9 | Covariate poverty: only speed and routing command are confirmed pre-treatment covariates (no weather/time-of-day fields verified) | Low | Adjustment (Section 6.3) stays modest and honest; if fields are absent, the adjusted estimator simply adds little, which is itself reported. |

## 11. Non-goals (scope guards)
No model training or fine-tuning. No closed-loop simulation. No leaderboard submission (the test split stays untouched). No accuracy chasing on the driving models. No dataset redistribution of any kind. The harness is the product.
