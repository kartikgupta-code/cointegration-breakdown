PYTHON  ?= python3
VENV    := .venv
PY      := $(VENV)/bin/python
JUPYTER := $(VENV)/bin/jupyter
NOTEBOOKS := $(sort $(wildcard notebooks/0*.ipynb))

.PHONY: install test lint reproduce site clean

install:  ## Create the virtual environment with pinned dependencies
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	$(VENV)/bin/pip install -e . --no-deps

test:  ## Run the unit tests
	$(PY) -m pytest -q

lint:  ## Static checks
	$(VENV)/bin/ruff check pairs tests scripts

reproduce:  ## Execute notebooks 01-05 in order, then rebuild the results page data (~5 min)
	@for nb in $(NOTEBOOKS); do \
		echo "Running $$nb"; \
		$(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 $$nb || exit 1; \
	done
	$(MAKE) site

site:  ## Export data for docs/index.html
	$(PY) scripts/export_site_data.py

clean:  ## Remove cached intermediate results (raw prices are kept)
	rm -f data/processed/*.pkl
