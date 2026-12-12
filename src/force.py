"""Reusable data preparation and analysis functions for Berkeley police use of force."""

import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency

PERIOD_ORDER = ["academic_term", "winter_break", "spring_break",
                "summer_break", "thanksgiving_break"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]


# Data preparation

def load_force_data(path="data/raw/use_of_force.csv"):
    """Read a raw use-of-force CSV at path and return a DataFrame."""
    return pd.read_csv(path)


def filter_study_period(df, start="2022-01-01", end="2025-12-31"):
    """Return a copy of records within the inclusive date range.

    df is the raw DataFrame; start and end are date strings. The result
    contains a normalized datetime column called date.
    """
    data = df.copy()
    data["date"] = pd.to_datetime(data["OccurredDate"], errors="coerce").dt.normalize()
    return data.loc[data["date"].between(start, end)].copy()


def filter_berkeley_records(df):
    """Return records explicitly marked as occurring within Berkeley."""
    return df.loc[df["NonBerkeley Address"] == False].copy()


def clean_force_records(df):
    """Remove duplicate rows and return a copy with numeric force_level.

    Non-numeric force levels are represented as missing values.
    """
    data = df.drop_duplicates().copy()
    data["force_level"] = pd.to_numeric(
        data["Use of Force Level"].str.extract(r"(\d+)")[0], errors="coerce")
    return data


def aggregate_force_incidents(df):
    """Return one row per incident from cleaned force records.

    Output columns are Incident Number, date, max_force_level and
    record_count. Missing incident identifiers or inconsistent dates
    raise ValueError.
    """
    if df["Incident Number"].isna().any():
        raise ValueError("Missing incident numbers.")
    if df["date"].isna().any():
        raise ValueError("Missing incident dates.")
    if (df.groupby("Incident Number")["date"].nunique() > 1).any():
        raise ValueError("Inconsistent dates within incidents.")
    return df.groupby("Incident Number", as_index=False).agg(
        date=("date", "first"), max_force_level=("force_level", "max"),
        record_count=("date", "size"))


def load_calendar(path="data/calendar/uc_berkeley_daily_calendar.csv"):
    """Read the daily calendar and combine fall and spring terms.

    Returns a DataFrame with the original period column and a new
    academic_period column.
    """
    calendar = pd.read_csv(path, parse_dates=["date"])
    calendar["academic_period"] = calendar["period"].replace({
        "fall_term": "academic_term", "spring_term": "academic_term"})
    return calendar


def merge_academic_calendar(incidents, calendar):
    """Attach calendar columns by date; reject unmatched incidents."""
    merged = incidents.merge(calendar, on="date", how="left", validate="many_to_one")
    if merged["academic_period"].isna().any():
        raise ValueError("Some incidents could not be matched to the calendar.")
    return merged


def daily_force_counts(incidents, calendar):
    """Return one row per calendar day, including zero-incident days.

    incidents must contain unique incident identifiers. The output
    contains all calendar columns and the integer incident_count column.
    """
    if not incidents["Incident Number"].is_unique:
        raise ValueError("Incident numbers must be unique.")
    counts = incidents.groupby("date").size().reset_index(name="incident_count")
    daily = calendar.merge(counts, on="date", how="left", validate="one_to_one")
    daily["incident_count"] = daily["incident_count"].fillna(0).astype(int)
    if daily["incident_count"].sum() != len(incidents):
        raise ValueError("Daily counts do not match the total incidents.")
    return daily


# Frequency analysis

def summarize_daily_rates(daily, group_cols):
    """Group daily counts by column name(s) and return an indexed summary.

    The output includes total_days, total_incidents and daily_rate.
    Only observed groups are included; zero-count days are retained.
    """
    return daily.groupby(group_cols, observed=True).agg(
        total_days=("date", "size"), total_incidents=("incident_count", "sum"),
        daily_rate=("incident_count", "mean"))


def frequency_by_period(daily, period_order=PERIOD_ORDER):
    """Return daily rate summaries indexed in the specified period order."""
    return summarize_daily_rates(daily, "academic_period").reindex(period_order)


def relative_frequency_change(frequency, baseline="academic_term"):
    """Return a frequency summary with percent change from a positive baseline."""
    result = frequency.copy()
    rate = result.loc[baseline, "daily_rate"]
    if pd.isna(rate) or rate <= 0:
        raise ValueError("Baseline rate must be positive.")
    result["pct_change"] = (result["daily_rate"] - rate) / rate * 100
    return result


def poisson_rate_intervals(frequency, alpha=0.05):
    """Return the frequency summary with exact Poisson rate interval bounds.

    frequency contains total_incidents and total_days; alpha is the
    significance level. Bounds are stored in ci_lower and ci_upper.
    """
    result = frequency.copy()
    counts, days = result["total_incidents"], result["total_days"]
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")
    if days.isna().any() or (days <= 0).any():
        raise ValueError("Observation days must be positive.")
    if counts.isna().any() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Incident counts must be nonnegative integers.")
    result["ci_lower"] = np.where(counts > 0, chi2.ppf(alpha / 2, 2 * counts) / (2 * days), 0)
    result["ci_upper"] = chi2.ppf(1 - alpha / 2, 2 * (counts + 1)) / (2 * days)
    return result


def frequency_by_year(daily):
    """Return daily rate summaries for each calendar year and academic period."""
    data = daily.copy()
    data["year"] = data["date"].dt.year
    return summarize_daily_rates(data, ["year", "academic_period"]).reset_index()


def rate_ratio_intervals(frequency, baseline="academic_term"):
    """Compare rates with a baseline using approximate 95% log-rate-ratio CIs.

    Returns non-baseline rows with rate_ratio, rr_lower and rr_upper.
    All rates and incident counts must be positive.
    """
    if (frequency[["daily_rate", "total_incidents"]] <= 0).any().any() or frequency[["daily_rate", "total_incidents"]].isna().any().any():
        raise ValueError("Rate ratios require positive rates and counts.")
    result = frequency.drop(baseline).copy()
    result["rate_ratio"] = result["daily_rate"] / frequency.loc[baseline, "daily_rate"]
    se = np.sqrt(1 / result["total_incidents"] + 1 / frequency.loc[baseline, "total_incidents"])
    result["rr_lower"] = np.exp(np.log(result["rate_ratio"]) - 1.96 * se)
    result["rr_upper"] = np.exp(np.log(result["rate_ratio"]) + 1.96 * se)
    return result


# Composition analysis

def prepare_force_records(cleaned, incidents):
    """Return unique force-number records with incident academic periods.

    Missing force numbers are excluded. Repeated nonmissing identifiers
    must agree on incident, force type and force level before deduplication.
    """
    records = cleaned.dropna(subset=["Use of Force Number"])
    cols = ["Incident Number", "Use of Force Type", "Use of Force Level"]
    if (records.groupby("Use of Force Number")[cols].nunique(dropna=False) > 1).any().any():
        raise ValueError("Conflicting values within force numbers.")
    records = records.drop_duplicates(subset="Use of Force Number").copy()
    records = records.merge(incidents[["Incident Number", "academic_period"]],
                            on="Incident Number", how="left", validate="many_to_one")
    if records["academic_period"].isna().any():
        raise ValueError("Unmatched force records.")
    return records


def force_level_counts(incidents, period_order=PERIOD_ORDER):
    """Return counts of incidents by academic period and maximum force level."""
    counts = pd.crosstab(incidents["academic_period"], incidents["max_force_level"]).reindex(
        index=period_order, columns=[1, 2, 3, 4], fill_value=0)
    counts.columns = ["Level 1", "Level 2", "Level 3", "Level 4"]
    return counts


def composition_percentages(counts):
    """Convert a count table to within-row percentages; empty rows are NaN."""
    return counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100


def force_type_summary(force_records):
    """Return counts and percentages of nonmissing force type labels."""
    summary = force_records["Use of Force Type"].value_counts().to_frame("count")
    summary["percentage"] = summary["count"] / summary["count"].sum() * 100
    return summary


def group_force_types(force_records, top_types):
    """Return a copy with force_type_group; other labels map to Other.

    Missing types are rejected rather than silently classified as Other.
    """
    result = force_records.copy()
    if result["Use of Force Type"].isna().any():
        raise ValueError("Missing force types must be handled explicitly.")
    result["force_type_group"] = result["Use of Force Type"].where(
        result["Use of Force Type"].isin(top_types), "Other")
    return result


def force_type_counts(force_records, top_types, period_order=PERIOD_ORDER):
    """Return counts by academic period and grouped force type."""
    return pd.crosstab(force_records["academic_period"], force_records["force_type_group"]).reindex(
        index=period_order, columns=list(top_types) + ["Other"], fill_value=0)


def composition_change(percentages, baseline="academic_term"):
    """Return percentage-point differences from the baseline, excluding it."""
    return percentages.subtract(percentages.loc[baseline], axis=1).drop(baseline)


# Temporal analysis

def add_temporal_variables(daily):
    """Return a copy with day_of_week, day_type and term_status columns."""
    result = daily.copy()
    result["day_of_week"] = pd.Categorical(result["date"].dt.day_name(), categories=DAY_ORDER, ordered=True)
    result["day_type"] = np.where(result["date"].dt.dayofweek < 5, "Weekday", "Weekend")
    result["term_status"] = np.where(result["academic_period"] == "academic_term", "Academic Term", "Academic Break")
    return result


def weekly_interaction_test(daily):
    """Fit nested Poisson models and test the day-of-week/status interaction.

    daily must contain incident_count, day_of_week and term_status.
    Returns (reduced_model, full_model, lr_stat, lr_df, p_value, dispersion).
    The likelihood ratio test assumes independent Poisson daily counts.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    reduced = smf.glm("incident_count ~ C(day_of_week) + C(term_status)", data=daily, family=sm.families.Poisson()).fit()
    full = smf.glm("incident_count ~ C(day_of_week) * C(term_status)", data=daily, family=sm.families.Poisson()).fit()
    statistic = 2 * (full.llf - reduced.llf)
    df = int(full.df_model - reduced.df_model)
    return reduced, full, statistic, df, chi2.sf(statistic, df), full.pearson_chi2 / full.df_resid
