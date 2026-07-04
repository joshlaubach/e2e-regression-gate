# e2e-regression-gate

**A regression benchmarking harness for end-to-end driving models. This repo is the gate that decides whether a driving model is allowed to ship. It is not a driving model.**

## In plain English

Self-driving companies constantly build new versions of their driving software. A new version can look better on average while being worse in exactly the rare situations that matter (construction zones, a pedestrian stepping out from behind a truck, an aggressive cut-in), because rare situations barely move an average. This project builds the examiner, not the driver: it makes two versions of driving software take the same test (hundreds of genuinely difficult real driving moments from the Waymo Open Dataset for End-to-End Driving, each pre-graded by expert human judges), sorts the results by situation type, and for each type renders an honest verdict:

- **PASS**: provably no worse than the currently shipped model,
- **FAIL**: provably worse,
- **INCONCLUSIVE**: not enough evidence to tell, which for rare situations is often the truthful answer.

The output is a one-page regression report a decision-maker can act on. It is the clinical trial, not the drug: invisible from outside the industry, but nothing ships without it.

## Status

| Phase | Deliverable | State |
|---|---|---|
| 0 | PLAN.md (design, verified facts, statistics spec) | Done |
| 1 | Data pipeline: streamed ingest, eval cache, taxonomy, data card | In progress |
| 2 | Model runs: kinematic floor, champion VLM, A/A replicate, quantized candidate | Pending |
| 3 | RFS scoring + statistical regression gate + stats unit tests | Pending |
| 4 | Regression report, technical writeup, self-critique | Pending |

See [PLAN.md](PLAN.md) for the full design, decision log, and risk register.

## Conventions

- **ASCII only**: every markdown and code file contains only ASCII characters, enforced by `tests/test_ascii.py`.
- **Math in KaTeX**: all mathematical notation uses `$...$` (inline) or `$$...$$` (display).
- **Two Python environments**: `env-data` (Linux/WSL2, TensorFlow + official Waymo tooling) and `env-model` (PyTorch). Artifacts flow between them as parquet/JSON files.
- **Nothing large in git**: raw data, caches, and model weights are gitignored and reproduced by `scripts/download_data.sh` and `scripts/download_weights.sh`.

## License and attribution

- **Code**: Apache-2.0 (see [LICENSE](LICENSE)). The license covers only the code in this repository.
- **Data**: this project uses the Waymo Open Dataset for End-to-End Driving (WOD-E2E), which is licensed by Waymo for **non-commercial use only** and requires registration at [waymo.com/open](https://waymo.com/open). **No dataset content (frames, images, labels) and no model weights are redistributed in this repository.** All published numbers are aggregate benchmark results.
- This work was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at [waymo.com/open/terms](https://waymo.com/open/terms/).
- This project is independent research / personal experimentation and is not affiliated with or endorsed by Waymo.
