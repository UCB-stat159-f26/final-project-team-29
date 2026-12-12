# Reproducible analysis workflow
.DEFAULT_GOAL := all
.PHONY: env all test

ENV_NAME = bpd-academic-calendar
RUN = conda run --no-capture-output -n $(ENV_NAME)
EXECUTE = $(RUN) jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=$(ENV_NAME) --ExecutePreprocessor.timeout=600

# Create or update the analysis environment.
env:
	conda env update -f environment.yml --prune
	$(RUN) python -m ipykernel install --user --name $(ENV_NAME)

# Execute notebooks in dependency order.
all:
	$(EXECUTE) calls_01_data.ipynb
	$(EXECUTE) calls_02_frequency.ipynb
	$(EXECUTE) calls_03_composition.ipynb
	$(EXECUTE) calls_04_temporal.ipynb
	$(EXECUTE) calls_05_model.ipynb
	$(EXECUTE) force_01_data.ipynb
	$(EXECUTE) force_02_frequency.ipynb
	$(EXECUTE) force_03_composition.ipynb
	$(EXECUTE) force_04_temporal.ipynb
	$(EXECUTE) force_05_report.ipynb
	$(EXECUTE) collisions_01_data.ipynb
	$(EXECUTE) collisions_02_frequency.ipynb
	$(EXECUTE) collisions_03_composition.ipynb
	$(EXECUTE) collisions_04_temporal.ipynb
	$(EXECUTE) cross_01_comparison.ipynb
	$(EXECUTE) cross_02_robustness.ipynb
	$(EXECUTE) main.ipynb

# Run the full test suite with coverage.
test:
	$(RUN) python -m pytest tests/ --cov=calls --cov=force --cov=collisions --cov=cross_dataset --cov-report=term-missing
