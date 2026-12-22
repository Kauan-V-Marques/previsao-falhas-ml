PYTHON ?= python
MODELO ?= modelos/modelo.joblib

.PHONY: help install lint format test cov train serve predict explain drift experiments docker notebook clean

help:  ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## Install the package with dev dependencies (editable)
	$(PYTHON) -m pip install -e ".[dev]"

lint:  ## Run ruff lint and format check (same as CI)
	ruff check .
	ruff format --check .

format:  ## Auto-format and fix lint issues
	ruff format .
	ruff check --fix .

test:  ## Run the test suite
	pytest

cov:  ## Run the tests with a coverage report
	pytest --cov --cov-report=term-missing

train:  ## Train the model and regenerate relatorio/ (metrics + charts)
	$(PYTHON) -m falhas.treinar --modelo $(MODELO)

serve: $(MODELO)  ## Start the API at http://localhost:5000
	MODELO=$(MODELO) flask --app falhas.api run

predict: $(MODELO)  ## Score the sample CSV in exemplos/
	$(PYTHON) -m falhas.prever exemplos/leituras.csv --modelo $(MODELO)

explain: $(MODELO)  ## Score the sample CSV and show the main factors of each prediction
	$(PYTHON) -m falhas.prever exemplos/leituras.csv --modelo $(MODELO) --explicar

drift: $(MODELO)  ## Check the drifted sample against the training profile (PSI)
	$(PYTHON) -m falhas.drift exemplos/leituras_deriva.csv --modelo $(MODELO) --falhar-em nunca -o deriva.json

experiments:  ## List the training runs recorded in experimentos/historico.jsonl
	$(PYTHON) -m falhas.experimentos

$(MODELO):
	$(PYTHON) -m falhas.treinar --modelo $(MODELO) --sem-graficos --relatorio /tmp/relatorio-previsao-falhas --sem-historico

docker:  ## Build the Docker image (trains the model during the build)
	docker build -t previsao-falhas .

notebook:  ## Rebuild and execute notebooks/analise.ipynb
	$(PYTHON) -m pip install -e ".[notebook]"
	$(PYTHON) notebooks/gerar_notebook.py

clean:  ## Remove caches and local build artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov relatorio-ci *.egg-info deriva.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
