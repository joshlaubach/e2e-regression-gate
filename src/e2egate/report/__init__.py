"""e2egate.report: renders the Phase 3 gate output (PLAN.md Section 7).

Owns: report/plot rendering only. Never recomputes or edits a verdict,
CI, p-value, or ship recommendation -- it consumes e2egate.gate.decisions
output as-is. See PLAN.md Section 8 for the full agent/phase boundary.
"""
