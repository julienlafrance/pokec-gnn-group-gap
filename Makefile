# Common targets: install, data, demo, results, test, lint, clean.
.DEFAULT_GOAL := help
RUN := uv run --no-sync
DEVICE ?= cpu

.PHONY: help install install-cuda data results test lint clean

help:         ## List the targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

install:      ## Create the environment, with the CPU build of PyTorch
	uv sync --locked --extra cpu

install-cuda: ## Create the environment, with the CUDA build of PyTorch
	uv sync --locked --extra cuda

.venv:
	$(MAKE) install

data: .venv   ## Download Pokec-z (50 MB) and check it
	$(RUN) pokec-fairness data pokec-z

results: .venv ## Regenerate the published results (DEVICE=cuda to use a GPU)
	$(RUN) pokec-fairness run configs/school_age.yaml --device $(DEVICE)

test: .venv   ## Run the tests (no download needed)
	$(RUN) pytest

lint: .venv   ## Static checks
	$(RUN) ruff check .
	$(RUN) ruff format --check .

clean:        ## Remove the environment, the caches and the downloaded data
	rm -rf .venv .pytest_cache .ruff_cache data
	find src tests -name __pycache__ -type d -prune -exec rm -rf {} +
