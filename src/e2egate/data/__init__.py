"""e2egate.data: raw-to-cache data pipeline (Phase 1).

Owns: ingest, the eval-cache layout contract, taxonomy, index
build/validation, the synthetic fixture generator, and the data card
renderer. Does not own metrics, statistics, model inference, or reports;
see PLAN.md Section 8 for the full agent/phase boundary.
"""
