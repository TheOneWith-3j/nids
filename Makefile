PYTHON ?= python3

.PHONY: install test lint core-demo advanced-demo dashboard

install:
	$(PYTHON) -m pip install -e ".[dev,dashboard]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

core-demo:
	$(PYTHON) run_pipeline.py --synthetic --quick

advanced-demo:
	$(PYTHON) run_advanced.py --synthetic --quick

dashboard:
	$(PYTHON) -m streamlit run apps/results_dashboard/app.py
