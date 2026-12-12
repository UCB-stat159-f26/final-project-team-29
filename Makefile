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
	$(EXECUTE) notebooks/calls/calls_01_data.ipynb
	$(EXECUTE) notebooks/calls/calls_02_frequency.ipynb
	$(EXECUTE) notebooks/calls/calls_03_composition.ipynb
	$(EXECUTE) notebooks/calls/calls_04_temporal.ipynb
	$(EXECUTE) notebooks/calls/calls_05_model.ipynb
	$(EXECUTE) notebooks/force/force_01_data.ipynb
	$(EXECUTE) notebooks/force/force_02_frequency.ipynb
	$(EXECUTE) notebooks/force/force_03_composition.ipynb
	$(EXECUTE) notebooks/force/force_04_temporal.ipynb
	$(EXECUTE) notebooks/force/force_05_report.ipynb
	$(EXECUTE) notebooks/collisions/collisions_01_data.ipynb
	$(EXECUTE) notebooks/collisions/collisions_02_frequency.ipynb
	$(EXECUTE) notebooks/collisions/collisions_03_composition.ipynb
	$(EXECUTE) notebooks/collisions/collisions_04_temporal.ipynb
	$(EXECUTE) notebooks/cross_dataset/cross_01_comparison.ipynb
	$(EXECUTE) notebooks/cross_dataset/cross_02_robustness.ipynb
	$(EXECUTE) main.ipynb

# Run the full test suite with coverage.
test:
	$(RUN) python -m pytest tests/ --cov=calls --cov=force --cov=collisions --cov=cross_dataset --cov-report=term-missing
