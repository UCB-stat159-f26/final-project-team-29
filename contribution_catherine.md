# Catherine Zhang — Individual Contributions

## Contributions

- Developed the cross-dataset analysis comparing calls for service,
  police use-of-force incidents, and traffic collisions across
  UC Berkeley academic terms and breaks from 2022 to 2025.
- Constructed an aligned daily dataset covering all 1,461 days.
- Compared incident frequency and normalized weekly temporal patterns.
- Conducted annual robustness checks, spring break transition analysis,
  and public holiday sensitivity analysis.
- Developed 13 reusable and documented Python functions in
  cross_dataset.py.
- Implemented 20 unit tests, achieving 98% statement coverage.
- Produced two analysis notebooks, five figures, and eleven
  processed CSV files.
- Reviewed the use-of-force analysis and its testing infrastructure.
- Verified the full team test suite in the original JupyterHub
  environment: 95 passing tests and 97% overall statement coverage.
- Updated the shared Makefile and environment configuration.
- Integrated cross-dataset findings into main.ipynb and README.md.

## Reflection

This project highlighted the importance of consistent data definitions,
complete calendar coverage, and appropriate reference periods when
comparing datasets with different incident frequencies.

The robustness analyses demonstrated that conclusions can depend on
baseline selection, particularly for relatively rare events such as
use-of-force incidents. I also learned the importance of distinguishing
descriptive associations from causal explanations.

Refactoring the analysis into reusable functions and implementing unit
tests improved the organization, reliability, and reproducibility of
the analytical workflow.
