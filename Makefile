# e2e-regression-gate build targets. The Makefile is the WSL2/Linux entry
# point; on Windows, call the same python modules directly.

.PHONY: help demo data predict score gate report test install-hooks audit lint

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
	@echo "  install-hooks  Install the pre-commit hook that strips camera frames from notebooks"
	@echo "  audit    Run the data-audit notebook in place (needs the real cache, else synthetic)"
	@echo "  lint     ruff check + format check (audit, results, api, notebooks, tests)"

demo:
	$(PY) scripts/run_demo.py

# download_data.sh distills each downloaded batch into data/cache itself
# (tag map included) and then deletes the raw shards, so there is no
# separate distill step here. Run it with env-data's python3 on PATH.
data:
	bash scripts/download_data.sh
	$(PY) -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; \
from e2egate.data import cache, datacard; \
df = cache.read_index(Path('data/cache')); \
datacard.write_data_card(df, Path('docs/data_card.md'), cache_root=Path('data/cache'))"

predict:
	$(PY) scripts/run_predictions.py --model kinematic
	$(PY) scripts/run_predictions.py --model qwen_zs_bf16
	$(PY) scripts/run_predictions.py --model qwen_zs_bf16_rep
	$(PY) scripts/run_predictions.py --model qwen_zs_int4

score:
	$(PY) scripts/score_predictions.py --model all

gate:
	$(PY) scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_bf16_rep \
		--out data/scores/gate_aa_placebo.csv
	$(PY) scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_int4 \
		--out data/scores/gate_champion_vs_int4.csv

report:
	$(PY) scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_bf16_rep \
		--out data/scores/gate_aa_placebo.csv --report-dir reports/aa_placebo --placebo
	$(PY) scripts/run_gate.py --control qwen_zs_bf16 --treatment qwen_zs_int4 \
		--out data/scores/gate_champion_vs_int4.csv --report-dir reports/champion_vs_int4

test:
	$(PY) -m pytest -q

install-hooks:
	cp scripts/pre-commit .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit

audit:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_audit.ipynb

LINT_FILES = src/e2egate/audit src/e2egate/results src/e2egate/api src/e2egate/data/disclosure.py scripts/strip_frame_outputs.py scripts/classify_failures.py scripts/run_keep_first_five.py src/e2egate/provenance.py scripts/dev/notebook_outputs.py notebooks/01_data_audit.ipynb notebooks/02_results_and_decision.ipynb tests

lint:
	ruff check $(LINT_FILES)
	ruff format --check $(LINT_FILES)
