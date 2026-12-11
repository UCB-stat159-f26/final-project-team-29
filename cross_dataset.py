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
    """Check that daily dates and academic periods match the calendar."""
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

    Returns one row per calendar date with nonnegative, nonmissing
    counts for all three incident types.
    """
    datasets = {
        "Calls for Service": calls,
        "Use of Force": force,
        "Traffic Collisions": collisions,
    }

    for name, df in datasets.items():
        validate_alignment(df, calendar, name)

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
    """Combine fall and spring terms into a single academic-term group."""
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
    """Calculate average daily incident counts by academic period."""
    return (
        daily.groupby("period_group")[COUNT_COLS]
        .mean()
        .reindex(PERIOD_ORDER)
    )


def percentage_changes(rates, baseline="academic_term"):
    """Calculate percentage changes relative to a baseline period."""
    return (rates.div(rates.loc[baseline]) - 1) * 100


def weekday_patterns(daily):
    """Calculate weekday rates and normalized weekday indices.

    Each weekday rate is normalized by the overall daily mean
    within its own academic session group (average = 100).

    Returns
    -------
    weekday_rates, session_rates, weekday_index : DataFrame
        Raw weekday means, session means, and normalized indices.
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

    Returns
    -------
    annual_rates, annual_changes : DataFrame
        Annual daily means and break-specific percentage changes.
    """
    data = daily.copy()
    data["year"] = data["date"].dt.year

    annual_rates = (
        data.groupby(["year", "period_group"])[COUNT_COLS]
        .mean()
    )

    annual_changes = annual_rates.reset_index()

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
    """Count the years with negative changes for each academic break."""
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
    daily : DataFrame
        Combined daily incident dataset with academic period groups.
    window_days : int
        Number of calendar days before and after each spring break.

    Returns
    -------
    spring_break_dates, transition : DataFrame
        Annual break dates and labeled transition observations.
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

    The local baseline pools all observations before and after
    spring break.

    Returns
    -------
    transition_rates, local_baseline, transition_changes
        Daily means, pooled baseline, and percentage changes.
    """
    transition_rates = (
        transition.groupby("transition_period")[COUNT_COLS]
        .mean()
        .reindex(TRANSITION_ORDER)
    )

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
    """Compare spring break changes using full-term and local baselines."""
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
    """Summarize public holiday coverage within each academic period."""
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

    Returns
    -------
    nonholiday_rates, nonholiday_changes, comparison : DataFrame
        Nonholiday daily means, percentage changes, and differences
        between the full and restricted samples.
    """
    nonholiday_daily = daily.loc[
        daily["is_public_holiday"] == False
    ].copy()

    nonholiday_rates = period_rates(nonholiday_daily)
    nonholiday_changes = percentage_changes(nonholiday_rates)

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