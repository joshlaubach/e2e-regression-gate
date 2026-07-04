# e2e-regression-gate build targets. The Makefile is the WSL2/Linux entry
# point; on Windows, call the same python modules directly.

.PHONY: help demo data predict score gate report test

PY ?= python

help:
	@echo "Targets:"
	@echo "  demo     Full gate + report on committed synthetic fixtures (no Waymo access needed)"
	@echo "  data     Phase 1: download + distill the WOD-E2E val split (registration + WSL2 required)"
	@echo "  predict  Phase 2: run model inference (kinematic + VLM variants)"
	@echo "  score    Phase 3: compute RFS for all prediction files"
	@echo "  gate     Phase 3: run the statistical regression gate"
	@echo "  report   Phase 4: render the regression report"
	@echo "  test     Run the test suite (includes ASCII compliance)"

demo:
	@echo "NOT IMPLEMENTED YET (lands with Phase 3/4): gate + report on synthetic fixtures"

data:
	@echo "NOT IMPLEMENTED YET (Phase 1): will call scripts/download_data.sh"

predict:
	@echo "NOT IMPLEMENTED YET (Phase 2)"

score:
	@echo "NOT IMPLEMENTED YET (Phase 3)"

gate:
	@echo "NOT IMPLEMENTED YET (Phase 3)"

report:
	@echo "NOT IMPLEMENTED YET (Phase 4)"

test:
	$(PY) -m pytest -q
