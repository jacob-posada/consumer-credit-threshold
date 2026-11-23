# Pipeline: data -> models -> figures -> note
# Each stage is filled in during the step named in its comment.

PYTHON ?= python
.DEFAULT_GOAL := help

.PHONY: help all data fetch clean-data diagnostics models h1 h2 h3 robustness figures note test lock check-env tidy

help:  ## List targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

all: data models figures note  ## Run the full pipeline

# ---- Data (week 1) -----------------------------------------------------------
data: fetch clean-data  ## Fetch and clean all data

fetch: check-env  ## Download raw data and record the vintage (steps 2-4)
	$(PYTHON) -m src.fetch

clean-data:  ## Build the analysis data set (step 5)
	$(PYTHON) -m src.clean

# ---- Models (weeks 2-5) ------------------------------------------------------
diagnostics:  ## Unit-root and cointegration tests (step 7)
	$(PYTHON) -m src.models.diagnostics

models: h1 h2 h3 robustness  ## Estimate every model

h1:  ## Local projections, VAR, instrument, placebo (steps 9-12)
	$(PYTHON) -m src.models.h1

h2:  ## Threshold, regime split, recursion, cross-checks (steps 14-17)
	$(PYTHON) -m src.models.h2

h3:  ## Lead-lag tests and parallel analysis (steps 18-19)
	$(PYTHON) -m src.models.h3

robustness:  ## Robustness table (step 20)
	$(PYTHON) -m src.models.robustness

# ---- Outputs (week 6) --------------------------------------------------------
figures:  ## Final figures (step 21)
	$(PYTHON) -m src.figures

note:  ## Render the research note (step 22)
	quarto render note/

# ---- Utilities ---------------------------------------------------------------
test:  ## Run the test suite
	$(PYTHON) -m pytest -q

lock:  ## Record exact package versions after install
	$(PYTHON) -m pip freeze > requirements.lock

check-env:  ## Confirm the FRED API key is set
	@$(PYTHON) -c "from src.config import fred_api_key; fred_api_key()" && echo "FRED API key found."

tidy:  ## Remove processed data and outputs (keeps raw downloads)
	rm -rf data/processed/* outputs/figures/* outputs/tables/*
	touch data/processed/.gitkeep outputs/figures/.gitkeep outputs/tables/.gitkeep
