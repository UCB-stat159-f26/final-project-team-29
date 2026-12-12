"""Helper functions for Berkeley traffic collision analysis.

Loads and cleans Berkeley Police Department collision data, checks time
formats, and combines the data with the UC Berkeley academic calendar.

All dates use Berkeley local time. The study period is 2022-01-01 to
2025-12-31, following the team's shared methodology.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIMEZONE = "America/Los_Angeles"
STUDY_START = "2022-01-01"
STUDY_END = "2025-12-31"

TERM_PERIODS = ("fall_term", "spring_term")
BREAK_PERIODS = ("winter_break", "spring_break", "summer_break", "thanksgiving_break")

PERIOD_ORDER = ["academic_term", "winter_break", "spring_break",
                "summer_break", "thanksgiving_break"]

INJURY_ORDER = ["No Injury", "Possible Injury", "Unspecified Injury",
                "Minor Injury", "Serious Injury", "Fatal"]

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"]


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make column names consistent across different versions of the data.

    Input:
        df: The original collision data as a pandas DataFrame.

    Output:
        A copy of the DataFrame with spaces and hyphens in column names
        replaced by underscores. The original DataFrame stays unchanged.
    """
    out = df.copy()
    out.columns = (out.columns.str.strip()
                   .str.replace(r"[\s\-]+", "_", regex=True))
    return out


def _to_local_date(values: pd.Series) -> pd.Series:
    """Convert date values into a consistent date format.

    Input:
        values: A pandas Series containing the original date values.

    Output:
        A Series of datetime values with the time set to midnight.
        Invalid dates become NaT. Timezone information is removed instead
        of converted because we only need the calendar date.
    """
    text = values.astype("string").str.strip()
    text = text.str.replace(r"(\+00(:?00)?|Z)$", "", regex=True)
    parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    return parsed.dt.normalize()


def load_collision_data(path: str) -> pd.DataFrame:
    """Load the raw collision data from a CSV file.

    Input:
        path: The file path to the Berkeley Police Department collision CSV.

    Output:
        A pandas DataFrame containing the original collision records with
        standardized column names. All values are initially read as strings
        to avoid changing the raw data during import.
    """
    return _standardize_columns(pd.read_csv(path, dtype=str, encoding="utf-8-sig"))


def check_local_time(df: pd.DataFrame, tz: str = TIMEZONE) -> pd.Series:
    """Check whether the Date and Time columns use Berkeley local time.

    Input:
        df: The raw collision DataFrame, which should contain DateTime,
            Date, and Time columns.
        tz: The time zone used for comparison. Defaults to
            "America/Los_Angeles".

    Output:
        A pandas Series containing three values:
        - n_compared: Number of rows that have valid values in all three
          date/time columns.
        - share_match_local: Percentage of rows where Date and Time match
          DateTime after converting it to local time.
        - share_match_utc: Percentage of rows where Date and Time match
          DateTime without timezone conversion.
    """
    df = _standardize_columns(df)
    utc = pd.to_datetime(df["DateTime"], errors="coerce", utc=True, format="mixed")
    local_clock = (_to_local_date(df["Date"])
                   + pd.to_timedelta(df["Time"].astype("string").str.strip(),
                                     errors="coerce"))
    ok = utc.notna() & local_clock.notna()
    as_local = utc[ok].dt.tz_convert(tz).dt.tz_localize(None).dt.floor("min")
    as_utc = utc[ok].dt.tz_localize(None).dt.floor("min")
    clock = local_clock[ok].dt.floor("min")
    n = int(ok.sum())
    return pd.Series({
        "n_compared": n,
        "share_match_local": float((as_local == clock).mean()) if n else np.nan,
        "share_match_utc": float((as_utc == clock).mean()) if n else np.nan,
    })


def clean_collision_data(df: pd.DataFrame, start: str = STUDY_START,
                         end: str = STUDY_END) -> pd.DataFrame:
    """Clean the collision data and prepare it for further analysis.

    Input:
        df: The raw collision DataFrame, usually loaded using
            load_collision_data().
        start: The first date to include in the analysis, in YYYY-MM-DD
            format. Defaults to 2022-01-01.
        end: The last date to include in the analysis, in YYYY-MM-DD
            format. Defaults to 2025-12-31.

    Output:
        A cleaned pandas DataFrame with one row per collision. It includes
        the collision ID, date, hour, day of the week, weekend indicator,
        time-of-day group, collision category, injury severity, and other
        available details.

        Rows without a valid date and duplicate records with the same
        ObjectId are removed. Only records within the selected date range
        are kept.
    """
    raw = _standardize_columns(df)
    out = pd.DataFrame(index=raw.index)
    out["object_id"] = pd.to_numeric(raw.get("ObjectId"), errors="coerce").astype("Int64")
    out["date"] = _to_local_date(raw["Date"])

    time = pd.to_timedelta(raw["Time"].astype("string").str.strip(), errors="coerce") \
        if "Time" in raw else pd.Series(pd.NaT, index=raw.index)
    hour = (time.dt.total_seconds() // 3600).astype("Int64")
    if "Hour" in raw:
        hour_col = pd.to_numeric(raw["Hour"], errors="coerce").round().astype("Int64")
        hour = hour.fillna(hour_col)
    hour = hour.where((hour >= 0) & (hour <= 23))
    out["hour"] = hour.astype("Int64")

    def text(col):
        if col not in raw:
            return pd.Series(pd.NA, index=raw.index, dtype="string")
        s = raw[col].astype("string").str.strip()
        return s.mask(s == "")

    out["pcf_category"] = text("PCF_Category").fillna("Unknown")
    out["pcf_description"] = text("PCF_Description")
    out["injury_severity"] = text("Injury_Severity").fillna("Unknown")
    out["involved_objects"] = text("Involved_Objects")
    out["party_at_fault"] = text("Party_at_Fault")

    out = out[out["date"].notna()]
    has_id = out["object_id"].notna()
    out = pd.concat([out[has_id].drop_duplicates("object_id"), out[~has_id]])
    out = out[out["date"].between(pd.Timestamp(start), pd.Timestamp(end))]

    out["day_of_week"] = pd.Categorical(out["date"].dt.day_name(),
                                        categories=WEEKDAYS, ordered=True)
    out["is_weekend"] = out["date"].dt.dayofweek >= 5
    out["time_of_day"] = classify_time_of_day(out["hour"])
    return out.sort_values(["date", "hour"]).reset_index(drop=True)


def classify_time_of_day(hour: pd.Series) -> pd.Series:
    """Group collision times into broader parts of the day.

    Input:
        hour: A pandas Series containing the hour of each collision,
            from 0 to 23. Missing values are allowed.

    Output:
        A pandas Series with the same index, assigning each hour to one
        of five groups:
        - AM rush: 7-9
        - Midday: 10-15
        - PM rush: 16-18
        - Evening: 19-22
        - Night: 23-6
        Missing or invalid hours are labeled as "Unknown".
    """
    h = pd.to_numeric(hour, errors="coerce").astype("float64")
    labels = np.select(
        [h.between(7, 9).to_numpy(bool), h.between(10, 15).to_numpy(bool),
         h.between(16, 18).to_numpy(bool), h.between(19, 22).to_numpy(bool),
         ((h >= 23) | (h <= 6)).to_numpy(bool)],
        ["AM rush", "Midday", "PM rush", "Evening", "Night"],
        default="Unknown")
    return pd.Series(labels, index=hour.index)


def load_calendar(path: str) -> pd.DataFrame:
    """Load the UC Berkeley academic calendar for the study period.

    Input:
        path: The file path to the daily academic calendar CSV.

    Output:
        A pandas DataFrame containing one row per calendar date and
        an additional period_group column.

        Fall and spring semesters are combined into "academic_term",
        while winter, spring, summer, and Thanksgiving breaks keep
        their original labels.
    """
    cal = pd.read_csv(path, parse_dates=["date"])
    for col in ("in_session", "is_weekend", "is_campus_holiday", "is_public_holiday"):
        if col in cal and cal[col].dtype == object:
            cal[col] = cal[col].astype(str).str.lower().eq("true")
    cal["period_group"] = np.where(cal["period"].isin(TERM_PERIODS),
                                   "academic_term", cal["period"])
    return cal


def daily_collision_counts(collisions: pd.DataFrame,
                           calendar: pd.DataFrame) -> pd.DataFrame:
    """Count the number of collisions recorded on each calendar day.

    Input:
        collisions: The cleaned collision DataFrame, which must contain
            a date column.
        calendar: The academic calendar DataFrame, with one row for
            each date in the study period.

    Output:
        A pandas DataFrame based on the academic calendar, with an
        additional n_collisions column showing the number of collisions
        on each date.

        Dates without any recorded collisions are assigned a count of 0.
        This allows us to include those days when calculating average
        daily collision counts.
    """
    counts = collisions.groupby("date").size().rename("n_collisions")
    out = calendar.merge(counts, left_on="date", right_index=True, how="left")
    out["n_collisions"] = out["n_collisions"].fillna(0).astype(int)
    return out


def frequency_by_period(daily: pd.DataFrame, group: str = "period_group",
                        reference: str = "academic_term") -> pd.DataFrame:
    """Compare daily collision frequency across different academic periods.

    Input:
        daily: The DataFrame returned by daily_collision_counts(),
            containing daily collision counts and academic period labels.
        group: The column used to separate the different periods.
            Defaults to "period_group".
        reference: The period used as the baseline for comparison.
            Defaults to "academic_term".

    Output:
        A pandas DataFrame with one row for each academic period.
        It includes:
        - n_days: Number of days in the period.
        - n_collisions: Total number of collisions.
        - mean_daily: Average daily collision count.
        - sd_daily: Standard deviation of daily collision counts.
        - rate_ratio: Collision rate compared with the reference period.
        - rr_low and rr_high: Lower and upper bounds of the 95% confidence
          interval for the rate ratio.
        - pct_change: Percentage change compared with the reference period.
    """
    g = daily.groupby(group)["n_collisions"]
    out = pd.DataFrame({"n_days": g.size(), "n_collisions": g.sum(),
                        "mean_daily": g.mean(), "sd_daily": g.std()})
    ref = out.loc[reference]
    out["rate_ratio"] = out["mean_daily"] / ref["mean_daily"]
    with np.errstate(divide="ignore"):
        se = np.sqrt(1 / out["n_collisions"] + 1 / ref["n_collisions"])
    out["rr_low"] = out["rate_ratio"] * np.exp(-1.96 * se)
    out["rr_high"] = out["rate_ratio"] * np.exp(1.96 * se)
    out["pct_change"] = 100 * (out["rate_ratio"] - 1)
    order = [p for p in PERIOD_ORDER if p in out.index]
    if len(order) == len(out):
        out = out.loc[order]
    return out


def composition_by_period(collisions: pd.DataFrame, column: str,
                          group: str = "period_group",
                          top_n: int | None = None,
                          order: list | None = None) -> pd.DataFrame:
    """Compare the distribution of collision categories across periods.

    Input:
        collisions: The cleaned collision DataFrame, which should also
            contain the academic period information.
        column: The column to analyze, such as "pcf_category" or
            "injury_severity".
        group: The column used to separate academic periods.
            Defaults to "period_group".
        top_n: Optional number of the most common categories to keep.
            Less common categories are combined into "All other".
        order: Optional list specifying the order of categories in
            the output.

    Output:
        A pandas DataFrame with collision categories as rows and
        academic periods as columns. Each value represents the percentage
        of collisions in that category within the corresponding period.
        Each period column adds up to 100%.
    """
    cat = collisions[column].astype("string")
    if top_n is not None:
        keep = cat.value_counts().index[:top_n]
        cat = cat.where(cat.isin(keep), "All other")
    table = pd.crosstab(cat, collisions[group], normalize="columns") * 100
    if order is not None:
        rows = [r for r in order if r in table.index]
        rows += [r for r in table.index if r not in rows]
        table = table.loc[rows]
    elif top_n is not None:
        rows = list(cat[cat != "All other"].value_counts().index)
        if "All other" in table.index:
            rows.append("All other")
        table = table.loc[rows]
    cols = [c for c in PERIOD_ORDER if c in table.columns]
    if len(cols) == table.shape[1]:
        table = table[cols]
    table.index.name = column
    table.columns.name = group
    return table


def hourly_distribution(collisions: pd.DataFrame,
                        by: str | None = None) -> pd.DataFrame:
    """Show how collisions are distributed across different hours of the day.

    Input:
        collisions: The cleaned collision DataFrame, which must contain
            an hour column. Rows with missing hours are excluded.
        by: An optional column used to split the results into groups,
            such as "in_session" or "is_weekend".

    Output:
        A pandas DataFrame indexed by hour (0-23).
        If by is not provided, the DataFrame contains one column named
        "pct", showing the percentage of collisions in each hour.
        If by is provided, each group gets its own percentage column.
    """
    d = collisions.dropna(subset=["hour"]).copy()
    d["hour"] = d["hour"].astype(int)
    hours = pd.Index(range(24), name="hour")
    if by is None:
        pct = d["hour"].value_counts(normalize=True).reindex(hours, fill_value=0) * 100
        return pct.to_frame("pct")
    table = pd.crosstab(d["hour"], d[by], normalize="columns") * 100
    return table.reindex(hours, fill_value=0)
