# Police Activity and the UC Berkeley Academic Calendar

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/UCB-stat159-f26/final-project-team-29/main)

STAT 159 final project, team 29.

**Website:** https://ucb-stat159-f26.github.io/final-project-team-29/

## Motivation and question

Many UC Berkeley students live in the neighborhoods next to campus, and most of them leave
town during Thanksgiving, winter break, spring break and the summer. Because the university
sets these dates in advance, breaks give a repeated, natural change in how many people are
around, which we use to study police activity in Berkeley.

**Research question:** How do the frequency, composition, and timing of calls for service,
police use-of-force incidents, and traffic collisions in Berkeley vary across UC Berkeley's
academic terms and breaks?

The main idea of the analysis is to compare the **campus area** (ZIP codes 94704, 94709 and
94720) with the **rest of Berkeley** on the same days. Holidays and seasons affect the whole
city, so a change that happens only near campus is more likely to be related to students.

The full report is in [`main.ipynb`](main.ipynb).

## Main results

**Calls for service (2022-2025):**

- During breaks, the campus area has about **13% fewer calls than expected in summer and
  21-23% fewer** in the other breaks, relative to the rest of the city.
- This happened in all 17 breaks from 2022 to 2025. ZIP codes far from campus show no
  similar pattern.
- The drop is mostly in **noise complaints** (57-86% fewer near campus), in calls from the
  public, and on Friday and Saturday nights.
- The pattern is consistent with fewer students being around, but the data cannot show who
  made each call.

**Use of force (2022-2025):**

- Academic terms average 0.80 incidents per day. Thanksgiving shows the largest drop at
  **56.1%**, followed by winter break at 16%. Summer barely changes, while spring break
  has 14.9% more incidents per day.
- Thanksgiving is the only break whose 95% rate ratio confidence interval excludes 1,
  although this comparison is based on only seven incidents and is not adjusted for
  multiple comparisons.
- The levels and types of force stay mostly the same across academic periods, with
  no statistically significant differences in either permutation test.
- Sundays have the highest daily incident rate. Weekends have slightly more incidents
  than weekdays, but weekly patterns do not differ significantly between terms and breaks.
- We compare incidents per calendar day rather than per resident or police encounter,
  so the results do not measure an individual's likelihood of experiencing use of force.
- Short breaks have relatively few incidents, and changes in student presence cannot
  be separated from holidays, seasonality and changes in police activity.

**Traffic collisions (2022-2025):**

- Academic terms average 2.53 collisions per day. Every break is lower. About 36% fewer over
  winter break and Thanksgiving, 32% fewer over spring break and 14% fewer in summer. The drop
  also holds on weekdays only and in every year from 2022 to 2025.
- Summer has the smallest drop, likely because summer sessions, internships and tourists keep
  traffic closer to normal.
- The causes of collisions stay mostly the same between terms and breaks. Turning/signaling
  and speed law violations are the top two causes in both periods.
- During terms there is an extra spike in collisions around 8 AM that is absent during breaks,
  likely reflecting the morning commute to class.
- These patterns are consistent with less student travel during breaks, but holidays, weather
  and travel seasons also change at the same time, so they do not prove a causal effect.

**Cross-dataset comparison and robustness (2022-2025):**

- Calls for service and traffic collisions have lower average daily
  counts during every academic break, with declines in all 16
  year-by-break comparisons for each dataset.
- Thanksgiving shows the largest pooled reductions across all three
  datasets: 26.4% for calls, 56.1% for use of force, and 36.7%
  for collisions.
- Use-of-force patterns are less consistent. The spring break
  estimate changes from +14.9% using the full-term baseline
  to -0.3% using a local baseline.
- Excluding public holidays preserves the direction of all 12
  incident-type-by-break comparisons.
- Weekly patterns remain broadly similar for calls and collisions
  across academic terms and breaks.

These citywide comparisons complement the dataset-specific analyses.
They describe associations rather than causal effects of student
presence.

See [cross-dataset comparison](notebooks/cross_dataset/cross_01_comparison.ipynb) and
[robustness analysis](notebooks/cross_dataset/cross_02_robustness.ipynb).

## Repository structure

```
main.ipynb                      main report (reads saved figures and tables only)
contributions.ipynb             author contributions and reflections

notebooks/                      analysis notebooks, run in this order:
  calls/                        Part 1: calls for service
    calls_01_data.ipynb             data and cleaning
    calls_02_frequency.ipynb        number of calls by period
    calls_03_composition.ipynb      types of calls and who started them
    calls_04_temporal.ipynb         day of week and hour of day
    calls_05_model.ipynb            regression model, placebo test, alternative explanations
  force/                        Part 2: use of force
    force_01_data.ipynb             data and cleaning
    force_02_frequency.ipynb        number of incidents by period
    force_03_composition.ipynb      types and levels of force
    force_04_temporal.ipynb         day of week and weekday/weekend patterns
    force_05_report.ipynb           summary of results
  collisions/                   Part 3: traffic collisions
    collisions_01_data.ipynb        data and cleaning
    collisions_02_frequency.ipynb   number of collisions by period
    collisions_03_composition.ipynb severity and causes
    collisions_04_temporal.ipynb    day of week and hour of day
  cross_dataset/                Part 4: all three datasets together
    cross_01_comparison.ipynb       frequency and weekday comparisons
    cross_02_robustness.ipynb       annual, spring break and holiday checks

src/                            functions used by the notebooks
  calls.py                      calls for service
  force.py                      use of force
  collisions.py                 traffic collisions
  cross_dataset.py              cross-dataset comparison
tests/                          tests for the four modules in src/

scripts/
  fetch_calls.py                downloads calls for service
  fetch_force.py                downloads use-of-force incidents
  fetch_collisions.py           downloads traffic collisions
  build_calendar.py             builds the daily academic calendar from registrar dates
data/
  raw/                          downloaded data for the three datasets
  calendar/                     academic calendar and the registrar PDFs it is based on
  processed/                    intermediate results saved by the notebooks
figures/                        figures saved by the notebooks

environment.yml                 conda environment
Makefile                        commands to set up the environment, run notebooks and tests
LICENSE                         license for code, text, figures and data
ai-documentation.txt            how each team member used AI tools
_quarto.yml                     Quarto website configuration (pages and sidebar)
index.qmd                       website home page with the Binder badge
.github/workflows/website.yml   builds the website and deploys it to GitHub Pages
```

## Setup

Create the conda environment (or update it if it already exists) and register it as a
Jupyter kernel:

```bash
make env
conda activate bpd-academic-calendar
```

## Running the analysis

The raw data is already included in the repository, so you can run the notebooks directly.
To run all notebooks in order, from the analysis notebooks to the main report:

```bash
make all
```

The order matters: each notebook uses files saved by the ones before it, and the
cross-dataset notebooks use the results of all three datasets.

To rebuild the input data from scratch (optional, needs internet):

```bash
python scripts/fetch_calls.py data/raw/calls_for_service_2022_2025.csv.gz
python scripts/fetch_force.py --overwrite
python scripts/fetch_collisions.py data/raw/traffic_collisions.csv
python scripts/build_calendar.py data/calendar
```

Note that BPD may update past records, so a new download can differ slightly from the
version used in our analysis. The calendar script reproduces the saved calendar exactly.

## Testing

```bash
make test
```

This runs all tests in `tests/` and reports test coverage.

## Website

The website is built with [Quarto](https://quarto.org/) from the notebooks and `index.qmd`.
To preview it locally (requires Quarto), run `quarto preview` in the project folder. The site uses the saved
notebook outputs, so run `make all` first if you changed any analysis. Every push to `main`
rebuilds the site and deploys it to GitHub Pages through `.github/workflows/website.yml`.

## Data sources

- Berkeley Police Department, [BPD Transparency Hub](https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/):
  - Calls for Service (`callsforservice_csv` feature service)
  - [Use of Force](https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/datasets/589c81d7e33f49748525c9c9df751ab7/explore)
  - Traffic Collisions (`Collision_Data_(2011_to_Current)` feature service)
- UC Berkeley Office of the Registrar,
  [academic calendars](https://registrar.berkeley.edu/calendars/academic-calendar/)
  for 2021-22 through 2025-26.

## License

Code is released under the BSD 3-Clause License, and text and figures under CC BY 4.0.
See [`LICENSE`](LICENSE) for details, including the terms for the data.
