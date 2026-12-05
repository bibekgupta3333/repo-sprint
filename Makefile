# repo-sprint monorepo tasks. Replaces the old package.json npm scripts.
# Usage: make <target>   (override the interpreter with PYTHON=...)

PYTHON ?= python3
APPS   := apps/common apps/agents apps/frontend apps/cli apps/agent-evaluations
export PYTHONPATH := $(subst $() ,:,$(APPS))$(if $(PYTHONPATH),:$(PYTHONPATH))

HOST ?= 0.0.0.0
PORT ?= 8000

.PHONY: help install install-dev lint format format-check test test-integration check run \
        ingest ingest-local org-pipeline synthetic calibrate prepare-training \
        chroma-ingest chroma-query experiment clean

help:  ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-18s %s\n", $$1, $$2}'

install:  ## Install runtime + evaluation dependencies (editable)
	$(PYTHON) -m pip install -e ".[eval]"

install-dev:  ## Install everything incl. ruff, pytest, pre-commit hooks
	$(PYTHON) -m pip install -e ".[eval,dev]"
	pre-commit install

lint:  ## Ruff lint
	ruff check apps

format:  ## Ruff format + autofix lint
	ruff format apps
	ruff check apps --fix

format-check:  ## Fail if formatting is needed
	ruff format --check apps

test:  ## Unit tests (no Ollama / network)
	$(PYTHON) -m pytest

test-integration:  ## Integration tests (needs Ollama running)
	$(PYTHON) -m pytest -m integration

check: lint format-check test  ## Lint + format check + tests (what CI runs)

run:  ## Start the web app on $(HOST):$(PORT)
	$(PYTHON) -m uvicorn sprint_frontend.app:app --host $(HOST) --port $(PORT) --reload

# ---- data / pipeline (pass extra flags with ARGS="...") ----
ingest:  ## GitHub API ingest: make ingest ARGS="golang go --diffs"
	$(PYTHON) -m sprint_cli.ingest $(ARGS)

ingest-local:  ## Local clone ingest: make ingest-local ARGS="repos/org/repo --owner org --repo repo --diffs"
	$(PYTHON) -m sprint_cli.ingest_local $(ARGS)

org-pipeline:  ## Org-wide pipeline: make org-pipeline ARGS="https://github.com/org --repo-count 5"
	$(PYTHON) -m sprint_cli.run_org_pipeline $(ARGS)

synthetic:  ## Generate synthetic sprints: make synthetic ARGS="--count 100 --personas auto"
	$(PYTHON) -m sprint_common.data.synthetic_generator $(ARGS)

calibrate:  ## Calibrate synthetic personas from all real sprints
	$(PYTHON) -m sprint_common.data.synthetic_generator --calibrate all

prepare-training:  ## Build training splits: make prepare-training ARGS="--config all"
	$(PYTHON) -m sprint_cli.prepare_training_data $(ARGS)

chroma-ingest:  ## Load data/ into ChromaDB: make chroma-ingest ARGS="--org X --repo Y"
	$(PYTHON) -m sprint_common.vectorstore $(ARGS)

chroma-query:  ## Run the ChromaDB query smoke test
	$(PYTHON) -m sprint_common.vectorstore --query-test

experiment:  ## Final experiment: make experiment ARGS="--out /tmp/exp --skip-llm"
	$(PYTHON) -m sprint_eval.final_experiment $(ARGS)

clean:  ## Remove caches
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -not -path './repos/*' -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build *.egg-info
