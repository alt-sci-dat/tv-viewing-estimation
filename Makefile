# Reproduce the whole project: make setup data experiments notebooks
# Data download needs ATUS_CONTACT_EMAIL (BLS asks for a contact address in the User-Agent).

NB_OUT := $(or $(TMPDIR),/tmp)/tvest-notebooks
NOTEBOOKS := $(sort $(wildcard notebooks/0*.ipynb))

.PHONY: help setup data experiments notebooks dashboard tableau refresh-check test test-fast lint format clean

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install dependencies and git hooks
	uv sync --locked
	uv run pre-commit install

data:  ## Download ATUS 2021-2023 and build the Parquet analysis table (Spark)
	uv run python scripts/download_atus.py
	uv run python scripts/build_analysis_table.py

experiments:  ## Re-run the imputation grid (about 20 min); other experiments run in the notebooks
	uv run python scripts/run_imputation_experiment.py

notebooks:  ## Execute every notebook in order (writes reports/ and dashboard/data/)
	mkdir -p $(NB_OUT)
	cd notebooks && for nb in $(notdir $(NOTEBOOKS)); do \
		echo "== $$nb"; \
		uv run jupyter nbconvert --to notebook --execute $$nb --output-dir $(NB_OUT) || exit 1; \
	done

dashboard:  ## Regenerate the Tableau CSV extracts only
	mkdir -p $(NB_OUT)
	cd notebooks && uv run jupyter nbconvert --to notebook --execute 07_dashboard_export.ipynb --output-dir $(NB_OUT)

tableau: dashboard  ## Regenerate the extracts and the Tableau workbook (.twb)
	uv run python scripts/build_tableau_workbook.py

refresh-check:  ## Is a newer ATUS year on bls.gov than the dashboard has? (needs ATUS_CONTACT_EMAIL)
	uv run python scripts/refresh.py check

test:  ## Run the full test suite (includes Spark tests; needs JDK 17/21)
	uv run pytest

test-fast:  ## Tests without Spark
	uv run pytest -m "not spark"

lint:  ## Lint and format check
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint and formatting
	uv run ruff check --fix .
	uv run ruff format .

clean:  ## Remove caches (keeps data and reports)
	rm -rf .pytest_cache .ruff_cache spark-warehouse metastore_db derby.log $(NB_OUT)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
