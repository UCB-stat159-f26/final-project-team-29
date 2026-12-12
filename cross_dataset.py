"""Functions for comparing Berkeley public safety activity across the
UC Berkeley academic calendar.

The module combines daily calls for service, use-of-force incidents,
and traffic collisions and provides cross-dataset comparisons and
robustness checks.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

COUNT_COLS = ["n_calls", "n_force", "n_collisions"]

INCIDENT_LABELS = {
    "n_calls": "Calls for Service",
    "n_force": "Use of Force",
    "n_collisions": "Traffic Collisions",
}

PERIOD_ORDER = [
    "academic_term",
    "thanksgiving_break",
    "winter_break",
    "spring_break",
    "summer_break",
]

BREAK_ORDER = PERIOD_ORDER[1:]

PERIOD_LABELS = {
    "academic_term": "Academic Term",
    "thanksgiving_break": "Thanksgiving Break",
    "winter_break": "Winter Break",
    "spring_break": "Spring Break",
    "summer_break": "Summer Break",
}

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

TRANSITION_ORDER = [
    "Before Break",
    "Spring Break",
    "After Break",
]


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def validate_alignment(df, calendar, name="Dataset"):
    """Check that daily dates and academic periods match the calendar.

    Parameters
    ----------
    df : pandas.DataFrame
        Daily dataset containing date and period columns.
    calendar : pandas.DataFrame
        Reference academic calendar containing date and period columns.
    name : str, optional
        Dataset name used in error messages. Defaults to "Dataset".

    Returns
    -------
    None
        Returns without a value if all validation checks pass.

    Raises
    ------
    ValueError
        If the calendar contains duplicate dates or the dataset's
        dates or academic periods do not match the calendar.
    """
    cal_sorted = calendar.sort_values("date").reset_index(drop=True)
    df_sorted = df.sort_values("date").reset_index(drop=True)

    if not cal_sorted["date"].is_unique:
        raise ValueError("Calendar contains duplicate dates.")

    if not df_sorted["date"].equals(cal_sorted["date"]):
        raise ValueError(f"{name}: date mismatch")

    if not df_sorted["period"].equals(cal_sorted["period"]):
        raise ValueError(f"{name}: period mismatch")


def combine_daily_counts(calls, force, collisions, calendar):
    """Combine three daily incident datasets using the academic calendar.

    Parameters
    ----------
    calls : pandas.DataFrame
        Daily calls for service with date, period, and n_calls columns.
    force : pandas.DataFrame
        Daily use-of-force incidents with date, period, and
        incident_count columns.
    collisions : pandas.DataFrame
        Daily traffic collisions with date, period, and
        n_collisions columns.
    calendar : pandas.DataFrame
        Shared academic calendar with one row per date.

    Returns
    -------
    pandas.DataFrame
        Date-sorted dataset retaining the calendar variables and
        nonnegative, nonmissing counts in n_calls, n_force, and
        n_collisions, with one row per calendar date.

    Raises
    ------
    ValueError
        If calendar alignment fails, dates are duplicated,
        calendar coverage is incomplete, or incident counts
        are missing or negative.
    """
    datasets = {
        "Calls for Service": calls,
        "Use of Force": force,
        "Traffic Collisions": collisions,
    }

    for name, df in datasets.items():
        validate_alignment(df, calendar, name)

    # Retain calendar variables as the common source of classifications.
    daily = (
        calendar
        .merge(
            calls[["date", "n_calls"]],
            on="date",
            validate="one_to_one",
        )
        .merge(
            force[["date", "incident_count"]],
            on="date",
            validate="one_to_one",
        )
        .merge(
            collisions[["date", "n_collisions"]],
            on="date",
            validate="one_to_one",
        )
        .rename(columns={"incident_count": "n_force"})
        .sort_values("date")
        .reset_index(drop=True)
    )

    if len(daily) != len(calendar):
        raise ValueError("Combined dataset does not cover the calendar.")

    if not daily["date"].is_unique:
        raise ValueError("Combined dataset contains duplicate dates.")

    if daily[COUNT_COLS].isna().any().any():
        raise ValueError("Missing incident counts.")

    if (daily[COUNT_COLS] < 0).any().any():
        raise ValueError("Negative incident counts.")

    return daily


def add_period_group(daily):
    """Combine fall and spring terms into a single academic-term group.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing a period column.

    Returns
    -------
    pandas.DataFrame
        Copy of the input with a period_group column in which
        fall_term and spring_term are replaced by academic_term.
        Other period classifications remain unchanged.
    """
    result = daily.copy()

    result["period_group"] = result["period"].replace({
        "fall_term": "academic_term",
        "spring_term": "academic_term",
    })

    return result


# ---------------------------------------------------------------------------
# Cross-dataset comparison
# ---------------------------------------------------------------------------

def period_rates(daily):
    """Calculate average daily incident counts by academic period.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing period_group and the three
        incident count columns defined in COUNT_COLS.

    Returns
    -------
    pandas.DataFrame
        Mean daily incident counts for each academic period,
        indexed and ordered according to PERIOD_ORDER.

    Notes
    -----
    The input should include zero-incident days so that each
    period's denominator represents all observed calendar days.
    """
    return (
        daily.groupby("period_group")[COUNT_COLS]
        .mean()
        .reindex(PERIOD_ORDER)
    )


def percentage_changes(rates, baseline="academic_term"):
    """Calculate percentage changes relative to a baseline period.

    Parameters
    ----------
    rates : pandas.DataFrame
        Daily incident rates indexed by academic period.
    baseline : str, optional
        Reference period in the index of rates.
        Defaults to "academic_term".

    Returns
    -------
    pandas.DataFrame
        Percentage changes calculated as
        (period rate / baseline rate - 1) * 100,
        retaining the input index and columns.

    Notes
    -----
    Baseline rates must be nonzero for finite percentage changes.
    """
    return (rates.div(rates.loc[baseline]) - 1) * 100


def weekday_patterns(daily):
    """Calculate weekday rates and normalized weekday indices.

    Each weekday rate is normalized by the overall daily mean
    within its own academic session group (average = 100).

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing period_group, day_of_week,
        and the incident count columns defined in COUNT_COLS.

    Returns
    -------
    weekday_rates : pandas.DataFrame
        Mean daily incident counts by session group and weekday.
    session_rates : pandas.DataFrame
        Overall daily means indexed by academic session group.
    weekday_index : pandas.DataFrame
        Weekday rates expressed as percentages of the corresponding
        session group's overall daily mean.

    Notes
    -----
    All academic breaks are pooled into one session group.
    Session means are calculated from individual daily observations,
    rather than unweighted averages of weekday means.
    Normalization requires nonzero session means.
    """
    data = daily.copy()

    data["session_group"] = np.where(
        data["period_group"] == "academic_term",
        "Academic Term",
        "Academic Break",
    )

    weekday_rates = (
        data.groupby(["session_group", "day_of_week"])[COUNT_COLS]
        .mean()
        .reset_index()
    )

    session_rates = (
        data.groupby("session_group")[COUNT_COLS]
        .mean()
    )

    # Normalize each weekday using its own session-group mean.
    weekday_index = weekday_rates.copy()

    for col in COUNT_COLS:
        weekday_index[col] = (
            weekday_index[col]
            / weekday_index["session_group"].map(session_rates[col])
            * 100
        )

    return weekday_rates, session_rates, weekday_index


# ---------------------------------------------------------------------------
# Annual robustness analysis
# ---------------------------------------------------------------------------

def annual_break_changes(daily):
    """Compare academic breaks with academic terms within each year.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing a datetime date column,
        period_group, and the incident count columns.

    Returns
    -------
    annual_rates : pandas.DataFrame
        Mean daily incident counts indexed by calendar year
        and academic period.
    annual_changes : pandas.DataFrame
        Break-specific percentage changes relative to the
        academic-term baseline of the corresponding year,
        with year and period_group as columns.

    Notes
    -----
    Year-specific baselines account for differences in overall
    incident frequency across calendar years. Each year should
    have a nonzero academic-term rate for each incident type.
    """
    data = daily.copy()
    data["year"] = data["date"].dt.year

    annual_rates = (
        data.groupby(["year", "period_group"])[COUNT_COLS]
        .mean()
    )

    annual_changes = annual_rates.reset_index()

    # Use a separate academic-term baseline for each calendar year.
    annual_baseline = (
        annual_changes[
            annual_changes["period_group"] == "academic_term"
        ]
        .set_index("year")[COUNT_COLS]
    )

    for col in COUNT_COLS:
        annual_changes[col] = (
            annual_changes[col]
            / annual_changes["year"].map(annual_baseline[col])
            - 1
        ) * 100

    annual_changes = annual_changes[
        annual_changes["period_group"].isin(BREAK_ORDER)
    ].copy()

    return annual_rates, annual_changes


def annual_consistency(annual_changes):
    """Count the years with negative changes for each academic break.

    Parameters
    ----------
    annual_changes : pandas.DataFrame
        Annual break-specific percentage changes, with one row
        per year-break combination and columns for period_group
        and each incident type.

    Returns
    -------
    pandas.DataFrame
        Number of negative annual changes for each break and
        incident type, with descriptive row and column labels.

    Notes
    -----
    Zero changes are not counted as reductions. The resulting
    counts describe directional consistency, not statistical
    significance.
    """
    return (
        annual_changes.groupby("period_group")[COUNT_COLS]
        .agg(lambda x: (x < 0).sum())
        .reindex(BREAK_ORDER)
        .rename(columns=INCIDENT_LABELS)
        .rename(index=PERIOD_LABELS)
    )


# ---------------------------------------------------------------------------
# Spring break transition analysis
# ---------------------------------------------------------------------------

def spring_break_windows(daily, window_days=14):
    """Extract spring break and surrounding observation windows.

    Parameters
    ----------
    daily : pandas.DataFrame
        Combined daily dataset with a datetime date column
        and period_group classifications.
    window_days : int, optional
        Number of calendar days before and after each spring
        break. Defaults to 14.

    Returns
    -------
    spring_break_dates : pandas.DataFrame
        Spring break start date, end date, and number of
        observed break days, indexed by calendar year.
    transition : pandas.DataFrame
        Daily observations within each transition window,
        including transition_period, break_year, and relative_day.
        Relative day zero represents the first day of spring break.

    Raises
    ------
    ValueError
        If window_days is less than one or no spring break
        dates are present.

    Notes
    -----
    The analysis assumes one contiguous spring break per year.
    The input should cover the full surrounding windows;
    this function does not generate missing calendar dates.
    """
    if window_days < 1:
        raise ValueError("window_days must be positive.")

    data = daily.copy()
    data["year"] = data["date"].dt.year

    spring_break_dates = (
        data[data["period_group"] == "spring_break"]
        .groupby("year")["date"]
        .agg(
            break_start="min",
            break_end="max",
            n_days="count",
        )
    )

    if spring_break_dates.empty:
        raise ValueError("No spring break dates found.")

    transition_frames = []

    for year, row in spring_break_dates.iterrows():
        start = row["break_start"]
        end = row["break_end"]

        window = data.loc[
            data["date"].between(
                start - pd.Timedelta(days=window_days),
                end + pd.Timedelta(days=window_days),
            )
        ].copy()

        # Classify dates relative to the inclusive spring break boundaries.
        window["transition_period"] = np.select(
            [
                window["date"] < start,
                window["date"] > end,
            ],
            [
                "Before Break",
                "After Break",
            ],
            default="Spring Break",
        )

        window["break_year"] = year
        window["relative_day"] = (window["date"] - start).dt.days

        transition_frames.append(window)

    transition = pd.concat(
        transition_frames,
        ignore_index=True,
    )

    return spring_break_dates, transition


def spring_transition_rates(transition):
    """Calculate transition rates relative to the surrounding days.

    Parameters
    ----------
    transition : pandas.DataFrame
        Daily transition observations containing transition_period
        and the incident count columns.

    Returns
    -------
    transition_rates : pandas.DataFrame
        Mean daily incident counts before, during, and after
        spring break, ordered according to TRANSITION_ORDER.
    local_baseline : pandas.Series
        Mean daily incident counts pooled across all observations
        before and after spring break.
    transition_changes : pandas.DataFrame
        Percentage changes in transition rates relative to
        the pooled local baseline.

    Notes
    -----
    The local baseline weights individual days equally rather
    than assigning equal weights to separate period averages.
    Finite percentage changes require nonzero baseline rates.
    """
    transition_rates = (
        transition.groupby("transition_period")[COUNT_COLS]
        .mean()
        .reindex(TRANSITION_ORDER)
    )

    # Pool individual surrounding days rather than averaging period means.
    local_baseline = (
        transition[
            transition["transition_period"].isin([
                "Before Break",
                "After Break",
            ])
        ][COUNT_COLS]
        .mean()
    )

    transition_changes = (
        transition_rates.div(local_baseline) - 1
    ) * 100

    return transition_rates, local_baseline, transition_changes


def compare_spring_baselines(daily, transition_rates, local_baseline):
    """Compare spring break changes using full-term and local baselines.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing period_group and incident counts.
    transition_rates : pandas.DataFrame
        Mean daily incident counts indexed by transition period,
        including a Spring Break row.
    local_baseline : pandas.Series
        Pooled pre-break and post-break daily means, indexed
        by incident count column.

    Returns
    -------
    pandas.DataFrame
        Spring break percentage changes relative to both baselines
        and their difference in percentage points (local minus
        full-term), indexed by descriptive incident labels.

    Notes
    -----
    Both reference baselines must be nonzero for finite
    percentage changes.
    """
    full_term_baseline = (
        daily.loc[
            daily["period_group"] == "academic_term",
            COUNT_COLS,
        ]
        .mean()
    )

    spring_break_rates = transition_rates.loc["Spring Break"]

    comparison = pd.DataFrame({
        "Full-term baseline (%)": (
            spring_break_rates / full_term_baseline - 1
        ) * 100,
        "Local baseline (%)": (
            spring_break_rates / local_baseline - 1
        ) * 100,
    })

    comparison["Difference (pp)"] = (
        comparison["Local baseline (%)"]
        - comparison["Full-term baseline (%)"]
    )

    return comparison.rename(index=INCIDENT_LABELS)


# ---------------------------------------------------------------------------
# Public holiday sensitivity analysis
# ---------------------------------------------------------------------------

def holiday_summary(daily):
    """Summarize public holiday coverage within each academic period.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing date, period_group, and
        a Boolean is_public_holiday indicator.

    Returns
    -------
    pandas.DataFrame
        Summary indexed by academic period, containing total_days,
        public_holidays, remaining_days, and holiday_share_pct.
    """
    summary = (
        daily.groupby("period_group")
        .agg(
            total_days=("date", "size"),
            public_holidays=("is_public_holiday", "sum"),
        )
        .reindex(PERIOD_ORDER)
    )

    summary["remaining_days"] = (
        summary["total_days"] - summary["public_holidays"]
    )

    summary["holiday_share_pct"] = (
        summary["public_holidays"]
        / summary["total_days"]
        * 100
    )

    return summary


def holiday_sensitivity(daily):
    """Compare academic break patterns with and without public holidays.

    Each sample uses its own academic-term baseline.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily dataset containing period_group, incident counts,
        and a Boolean is_public_holiday indicator.

    Returns
    -------
    nonholiday_rates : pandas.DataFrame
        Mean daily incident counts by academic period after
        excluding designated public holidays.
    nonholiday_changes : pandas.DataFrame
        Percentage changes relative to the restricted sample's
        academic-term baseline.
    comparison : pandas.DataFrame
        Break-specific percentage changes for both samples and
        their differences in percentage points (restricted minus
        full sample), with hierarchical columns and descriptive
        incident and period labels.

    Notes
    -----
    The comparison requires nonzero academic-term rates in
    both samples. Excluding designated holidays does not
    necessarily remove holiday-related activity on nearby days.
    """
    nonholiday_daily = daily.loc[
        daily["is_public_holiday"] == False
    ].copy()

    nonholiday_rates = period_rates(nonholiday_daily)
    nonholiday_changes = percentage_changes(nonholiday_rates)

    # Recalculate the reference baseline separately for each sample.
    full_sample_rates = period_rates(daily)
    full_sample_changes = percentage_changes(full_sample_rates)

    comparison = pd.concat(
        {
            "Full Sample": full_sample_changes,
            "Excluding Public Holidays": nonholiday_changes,
            "Difference (pp)": (
                nonholiday_changes - full_sample_changes
            ),
        },
        axis=1,
    )

    comparison = (
        comparison
        .loc[BREAK_ORDER]
        .rename(columns=INCIDENT_LABELS, level=1)
        .rename(index=PERIOD_LABELS)
    )

    return nonholiday_rates, nonholiday_changes, comparison
