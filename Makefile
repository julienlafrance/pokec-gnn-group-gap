.DEFAULT_GOAL := help
RUN := uv run --no-sync
DEVICE ?= cpu

.PHONY: help install install-cuda data demo results figure test lint clean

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

demo: .venv   ## Train an MLP, GraphSAGE and a reweighted GraphSAGE on a subgraph, on the CPU
	$(RUN) pokec-fairness run configs/demo.yaml --output output/demo

results: .venv ## Regenerate the two experiments, the probes and the figure (DEVICE=cuda to use a GPU)
	$(RUN) pokec-fairness run configs/school_age.yaml --device $(DEVICE)
	$(RUN) pokec-fairness run configs/school_age_no_university.yaml --device $(DEVICE)
	$(RUN) pokec-fairness probe configs/school_age.yaml --device $(DEVICE)
	$(RUN) python scripts/describe_data.py > results/data_description.json
	$(MAKE) figure

figure: .venv ## Redraw the figure of the README from the published results
	$(RUN) pokec-fairness figure results/school_age/runs.csv \
		results/school_age_no_university/runs.csv docs/excess_gap.png

test: .venv   ## Run the tests (no download needed)
	$(RUN) pytest

lint: .venv   ## Static checks
	$(RUN) ruff check .
	$(RUN) ruff format --check .

clean:        ## Remove the environment, the caches, the downloaded data and the demo output
	rm -rf .venv .pytest_cache .ruff_cache data output
	find src tests -name __pycache__ -type d -prune -exec rm -rf {} +
