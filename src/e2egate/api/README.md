# e2egate.api: HTTP service over the gate

A small, stateless FastAPI app for a future personal-website demo. It serves
**no dataset content**: it only computes statistics on rows the caller sends,
and keeps nothing (no files, no database, no request bodies).

## Run

```bash
pip install -e ".[api]"
uvicorn e2egate.api.app:create_app --factory --port 8000
```

The gate configuration is loaded once at startup from `E2E_GATE_CONFIG`
(default `<repo>/configs/gate.yaml`). `configs/` is not part of the installed
wheel, so a non-editable install must set the variable. A missing file stops
startup with a clear message. Interactive docs: `http://localhost:8000/docs`.

## Endpoints

Every JSON response except `/health` (a bare object) is an envelope `{"data": ..., "error": ...}`; exactly one
is non-null. Non-finite numbers (NaN, inf) are returned as `null`.

| Method and path | Purpose |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /power?n=&sigma=&delta=&alpha_corrected=&power=` | `{n_star, mde_at_n, achievable}`; null with `achievable: false` when the target is unreachable |
| `POST /gate` | body `{control, treatment, seed?}`; returns `{ship_recommendation, blocking_groups, table}` (12 groups) |

`alpha_corrected` is the per-group level **after** Bonferroni correction
(alpha / 12 for the gate), not the family-wise alpha.

A scored row has the fields of `e2egate.eval.scoring.SCORED_COLUMNS`:
`scenario_id`, `model_id`, `cluster` (one of `e2egate.data.taxonomy.CLUSTERS`),
`rfs` (finite, 0 to 10), `is_fully_within_trust_region` (bool or null),
`failure_flag`. Control and treatment must cover the same scenario ids, each
once, with the same cluster per id. Unknown fields are rejected.

## Deploying the demo

- Run a single uvicorn worker with a connection cap:
  `uvicorn e2egate.api.app:create_app --factory --workers 1 --limit-concurrency 4`.
- `POST /gate` is guarded in-process: at most `E2E_GATE_MAX_CONCURRENCY` (default 2)
  run at once, extra requests get 503 with `Retry-After`. A full-size request can use
  well over 100 MB per bootstrap call at the default `configs/gate.yaml`, so size this
  against the host's memory.
- Put a reverse proxy in front that enforces a 1 MiB body cap and a request timeout
  (the app also caps the body itself, counting streamed bytes), plus rate limiting
  and any auth or CORS policy.
- In production set `E2E_GATE_DOCS=0` to turn off `/docs`, `/redoc` and `/openapi.json`.

## Limits and safety

- At most 1,000 rows per side; request bodies over 1 MiB get 413 (a declared
  `Content-Length` is checked first; chunked bodies are counted as they stream in).
- The same `seed` gives byte-identical results.
- Error text is generic and never echoes request content or scenario ids; the
  detail goes to the server log (logger `e2egate.api`), so protect those logs.
- `POST /gate` is CPU-bound (bootstrap and permutation work for every group).
  **Rate limiting, request timeouts, authentication and CORS belong to the
  deployment** (reverse proxy or gateway); the app has none of them.

## Example (synthetic data)

```python
import random

import httpx

clusters = [
    "Construction",
    "Intersection",
    "Pedestrians",
    "Cyclists",
    "Multi-Lane Maneuvers",
    "Single-Lane Maneuvers",
    "Cut-ins",
    "Foreign Object Debris",
    "Special Vehicles",
    "Spotlight",
    "Others",
]
rng = random.Random(0)


def rows(shift):
    return [
        {
            "scenario_id": f"demo-{i}",
            "model_id": "demo",
            "cluster": clusters[i % 11],
            "rfs": min(10.0, max(0.0, rng.gauss(8.0 + shift, 0.5))),
            "is_fully_within_trust_region": True,
            "failure_flag": False,
        }
        for i in range(66)
    ]


body = {"control": rows(0.0), "treatment": rows(-0.3), "seed": 1}
reply = httpx.post("http://localhost:8000/gate", json=body, timeout=60).json()
print(reply["data"]["ship_recommendation"], reply["data"]["blocking_groups"])
```

```bash
curl "http://localhost:8000/power?n=40&sigma=0.8&delta=0.25&alpha_corrected=0.0042&power=0.8"
```
