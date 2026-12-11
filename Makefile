.PHONY: env all test

# Create the environment, or update it if it already exists
env:
	conda env update -f environment.yml --prune
	conda run -n bpd-academic-calendar python -m ipykernel install --user --name bpd-academic-calendar

all:
	jupyter nbconvert --to notebook --execute --inplace calls_01_data.ipynb
	jupyter nbconvert --to notebook --execute --inplace calls_02_frequency.ipynb
	jupyter nbconvert --to notebook --execute --inplace calls_03_composition.ipynb
	jupyter nbconvert --to notebook --execute --inplace calls_04_temporal.ipynb
	jupyter nbconvert --to notebook --execute --inplace calls_05_model.ipynb
	jupyter nbconvert --to notebook --execute --inplace collisions_01_data.ipynb
	jupyter nbconvert --to notebook --execute --inplace collisions_02_frequency.ipynb
	jupyter nbconvert --to notebook --execute --inplace collisions_03_composition.ipynb
	jupyter nbconvert --to notebook --execute --inplace collisions_04_temporal.ipynb

test:
	pytest tests/
