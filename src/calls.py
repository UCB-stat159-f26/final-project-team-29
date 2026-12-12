"""Functions for analyzing Berkeley PD calls for service across the UC Berkeley
academic calendar.

Example usage::

    import calls
    cfs = calls.load_calls("data/raw/calls_for_service_2022_2025.csv.gz")
    cal = calls.load_calendar("data/calendar/uc_berkeley_daily_calendar.csv")
    daily = calls.daily_counts(cfs, cal)
    calls.period_summary(daily)
"""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# ZIP codes bordering campus: Southside (94704), Northside (94709), and campus
# itself (94720). Campus is mostly patrolled by UCPD, so 94720 has few BPD calls.
CAMPUS_ZIPS = [94704, 94709, 94720]

# Order used for tables and plots.
PERIOD_ORDER = ["fall_term", "spring_term", "thanksgiving_break",
                "winter_break", "spring_break", "summer_break"]

# Monday first, so weekends sit together at the end of plots.
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]

# Who started the call, based on the "Source" column.
PUBLIC_SOURCES = ["Telephone", "911 Call", "OnLine", "Cellular", "Voice over Internet Protocol"]
OFFICER_SOURCES = ["Officer Initiated", "On View", "Traffic Stop"]

# Broad call categories. Keys are categories; values are BPD call codes
# (the part of Call_Type between "CFS " and " - ").
CALL_CATEGORIES = {
    "noise":                 ["415E"],
    "disturbance":           ["415", "LDRPT", "647F", "DEMO", "RIOT"],
    "domestic":              ["415F", "273 5", "243E1", "TROV", "TROL", "CRTVIO", "CRTRPT"],
    "violent_crime":         ["242", "243", "245", "211", "212 5", "215", "261", "220",
                              "288", "207", "417", "GUN", "1071", "246", "244", "HATE"],
    "property_crime":        ["484", "487", "459", "459A", "10851", "10852", "10855", "594",
                              "530 5", "451", "DAMAGE", "470", "496", "484C", "537",
                              "4390", "RECOVR"],
    "collision":             ["1180", "1181", "1182", "1183", "20001", "20002"],
    "traffic_parking":       ["PRKVIO", "TRFHAZ", "23103", "23152", "23109", "23110",
                              "1124", "VCVIO", "VREL", "LJ"],
    "officer_stop":          ["T", "1194", "1194B", "KNOCK"],
    "alarm_security":        ["SEC", "1033A", "1033S", "1033G", "1033T"],
    "suspicious_trespass":   ["SUSCIR", "SUSPER", "SUSVEH", "1196", "1070", "602L"],
    "welfare_mental_health": ["1042", "5150", "MED2", "1053", "1057", "1057AR", "601",
                              "601I", "FNDPER", "DBF", "1067", "FALL"],
    "911_unknown":           ["W911", "A911", "UNK"],
    "service_assist":        ["ADVICE", "AID", "FLAG", "FOUND", "LOST", "INFO", "OUTAID",
                              "1062B", "1148", "1198"],
    "ordinance_misc_crime":  ["PCVIO", "BMCVIO", "BPVIO", "DRUGS", "653M", "314", "330",
                              "647J", "647AB", "ILLDMP"],
    # anything not listed above (animal calls, admin tasks, rare codes) -> "other"
}

# Flip the dictionary so we can look up a category from a code.
CODE_TO_CATEGORY = {code: cat for cat, codes in CALL_CATEGORIES.items() for code in codes}


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

def parse_call_code(call_type):
    """Get the short call code from a Call_Type string.

    Parameters
    ----------
    call_type : str or None
        For example "CFS 415E - Noise Disturbance".

    Returns
    -------
    str or None
        The code ("415E"), or None if call_type is missing.

    Examples
    --------
    >>> parse_call_code("CFS 530 5 - Identity Theft")
    '530 5'
    >>> parse_call_code("A4TECH")
    'A4TECH'
    """
    if not isinstance(call_type, str):
        return None
    code = call_type.split(" - ")[0]      # drop the description
    code = code.removeprefix("CFS ")      # drop the "CFS " prefix
    return code.strip()


def categorize_call_type(call_type):
    """Map a Call_Type string to one of the categories in CALL_CATEGORIES.

    Parameters
    ----------
    call_type : str or None
        Raw Call_Type value.

    Returns
    -------
    str
        Category name, "other" if the code is not listed, or "missing".
    """
    code = parse_call_code(call_type)
    if code is None:
        return "missing"
    return CODE_TO_CATEGORY.get(code, "other")


def call_initiator(source):
    """Classify who started a call from the Source column.

    Parameters
    ----------
    source : str or None
        Raw Source value, e.g. "911 Call" or "Officer Initiated".

    Returns
    -------
    str
        "public", "officer", or "other".
    """
    if source in PUBLIC_SOURCES:
        return "public"
    if source in OFFICER_SOURCES:
        return "officer"
    return "other"


# ---------------------------------------------------------------------------
# Loading data
# ---------------------------------------------------------------------------

def load_calls(path, campus_zips=CAMPUS_ZIPS):
    """Read the calls file and add the columns used in the analysis.

    Parameters
    ----------
    path : str
        CSV (can be gzipped) saved by scripts/fetch_calls.py. CreateDatetime
        is already in Pacific time.
    campus_zips : list of int
        ZIP codes counted as the campus area.

    Returns
    -------
    pandas.DataFrame
        The raw columns plus: datetime, date, hour, day_of_week, call_code,
        category, initiator, campus_area.
    """
    df = pd.read_csv(path, dtype={"Incident_Number": str, "ZIP_Code": "Int64"})

    # time columns
    df["datetime"] = pd.to_datetime(df["CreateDatetime"])
    df["date"] = df["datetime"].dt.normalize()     # midnight of that day
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_name()

    # what kind of call, and who started it
    df["call_code"] = df["Call_Type"].map(parse_call_code)
    df["category"] = df["Call_Type"].map(categorize_call_type)
    df["initiator"] = df["Source"].map(call_initiator)

    # location: missing ZIP codes count as not campus area
    df["campus_area"] = df["ZIP_Code"].isin(campus_zips).fillna(False).astype(bool)
    return df


def load_calendar(path):
    """Read the daily academic calendar made by scripts/build_calendar.py.

    Parameters
    ----------
    path : str
        Path to uc_berkeley_daily_calendar.csv.

    Returns
    -------
    pandas.DataFrame
        One row per day. "period" is an ordered categorical (PERIOD_ORDER).
    """
    cal = pd.read_csv(path, parse_dates=["date"])
    cal["period"] = pd.Categorical(cal["period"], categories=PERIOD_ORDER, ordered=True)
    return cal


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def daily_counts(calls, calendar, mask=None, name="n_calls"):
    """Count calls per day and attach the calendar labels.

    Days with no calls are kept with a count of 0.

    Parameters
    ----------
    calls : pandas.DataFrame
        Output of load_calls.
    calendar : pandas.DataFrame
        Output of load_calendar.
    mask : pandas.Series of bool, optional
        Keep only these rows of calls, e.g. calls["category"] == "noise".
    name : str
        Name of the new count column.

    Returns
    -------
    pandas.DataFrame
        The calendar with one extra column, `name`.
    """
    if mask is not None:
        calls = calls[mask]
    counts = calls.groupby("date").size().rename(name)
    out = calendar.merge(counts, left_on="date", right_index=True, how="left")
    out[name] = out[name].fillna(0).astype(int)   # no calls that day -> 0
    return out


def period_summary(daily, count_col="n_calls", by="period"):
    """Average daily count in each academic period.

    Parameters
    ----------
    daily : pandas.DataFrame
        Output of daily_counts.
    count_col : str
        Column holding the daily counts.
    by : str
        Column to group by.

    Returns
    -------
    pandas.DataFrame
        n_days, mean, sd, se (standard error of the mean), and pct_vs_term
        (percent difference from the average in-session day).
    """
    g = daily.groupby(by, observed=True)[count_col]
    out = pd.DataFrame({"n_days": g.size(), "mean": g.mean(), "sd": g.std()})
    out["se"] = out["sd"] / np.sqrt(out["n_days"])

    term_mean = daily.loc[daily["in_session"], count_col].mean()
    out["pct_vs_term"] = 100 * (out["mean"] / term_mean - 1)
    return out


def composition_by_period(calls, calendar, col="category", by="period"):
    """Share of calls in each category within each period.

    Parameters
    ----------
    calls : pandas.DataFrame
        Output of load_calls.
    calendar : pandas.DataFrame
        Output of load_calendar.
    col : str
        Column to compute shares of (default "category").
    by : str
        Calendar column to split by (default "period").

    Returns
    -------
    pandas.DataFrame
        Rows are periods, columns are categories; each row sums to 1.
    """
    merged = calls.merge(calendar[["date", by]], on="date")
    return pd.crosstab(merged[by], merged[col], normalize="index")


def hourly_profile(calls, calendar, by="in_session"):
    """Share of calls in each hour of the day, by group.

    Parameters
    ----------
    calls : pandas.DataFrame
        Output of load_calls.
    calendar : pandas.DataFrame
        Output of load_calendar.
    by : str
        Calendar column to split by (default "in_session").

    Returns
    -------
    pandas.DataFrame
        Rows are hours 0-23, columns are groups; each column sums to 1.
    """
    merged = calls.merge(calendar[["date", by]], on="date")
    table = pd.crosstab(merged["hour"], merged[by], normalize="columns")
    return table.reindex(range(24), fill_value=0.0)   # make sure all 24 hours appear


def weekday_profile(daily, count_col="n_calls", by="in_session"):
    """Average daily count for each day of the week, by group.

    Uses averages rather than shares because a period does not always
    contain the same number of each weekday.

    Parameters
    ----------
    daily : pandas.DataFrame
        Output of daily_counts (needs a day_of_week column).
    count_col : str
        Column holding the daily counts.
    by : str
        Calendar column to split by (default "in_session").

    Returns
    -------
    pandas.DataFrame
        Rows are Monday-Sunday, columns are groups, values are mean calls per day.
    """
    table = daily.pivot_table(index="day_of_week", columns=by, values=count_col,
                              aggfunc="mean", observed=True)
    return table.reindex(DAY_ORDER)   # Monday-Sunday order instead of alphabetical


def compare_to_control(daily, treat_col, control_col, by="period"):
    """Compare the change across periods in a treated area vs. a control area.

    Holidays and seasons affect the whole city, but students leaving should
    mostly affect the campus area. Dividing the campus change by the change
    in the rest of the city removes the citywide part.

    Parameters
    ----------
    daily : pandas.DataFrame
        Output of daily_counts, with one column for each area.
    treat_col : str
        Daily counts in the treated area (e.g. "n_campus").
    control_col : str
        Daily counts in the control area (e.g. "n_rest").
    by : str
        Column to group by (default "period").

    Returns
    -------
    pandas.DataFrame
        treat_pct and control_pct: percent difference from the average
        in-session day in each area. relative_pct: how much more (or less) the
        treated area changed than the control area, in percent.
    """
    treat = period_summary(daily, treat_col, by)["pct_vs_term"]
    control = period_summary(daily, control_col, by)["pct_vs_term"]
    out = pd.DataFrame({"treat_pct": treat, "control_pct": control})
    # ratio of ratios: e.g. campus -30% and rest -10% -> 0.7 / 0.9 - 1 = -22%
    out["relative_pct"] = 100 * ((1 + treat / 100) / (1 + control / 100) - 1)
    return out


def academic_blocks(daily):
    """Number each continuous stretch of the same period.

    For example, summer 2023 is one block and fall term 2023 (before
    Thanksgiving) is the next. Used to treat each break as one unit.

    Parameters
    ----------
    daily : pandas.DataFrame
        One row per day with "date" and "period" columns.

    Returns
    -------
    pandas.Series of int
        Block number for each row (1, 2, 3, ... in date order), aligned with
        `daily`'s index.
    """
    ordered = daily.sort_values("date")
    new_block = ordered["period"] != ordered["period"].shift()   # True where the period changes
    return new_block.cumsum().reindex(daily.index)


def break_by_break(daily, treat_col, control_col):
    """Relative change in the treated area for each individual break.

    Each break is compared with the semester block right before it (or right
    after it, for a break at the start of the data).

    Parameters
    ----------
    daily : pandas.DataFrame
        One row per day with date, period, in_session and the two count columns.
    treat_col, control_col : str
        Daily counts in the treated and control areas.

    Returns
    -------
    pandas.DataFrame
        One row per break: period, start date, n_days and relative_pct, which
        is how much more (or less) the treated area changed than the control
        area, in percent, as in compare_to_control.
    """
    daily = daily.assign(block=academic_blocks(daily))
    blocks = daily.groupby("block").agg(
        period=("period", "first"), start=("date", "min"), n_days=("date", "size"),
        in_session=("in_session", "first"),
        treat=(treat_col, "mean"), control=(control_col, "mean"))

    semesters = blocks[blocks["in_session"]]
    rows = []
    for b, brk in blocks[~blocks["in_session"]].iterrows():
        before = semesters[semesters.index < b]
        ref = before.iloc[-1] if len(before) else semesters[semesters.index > b].iloc[0]
        rel = (brk["treat"] / ref["treat"]) / (brk["control"] / ref["control"]) - 1
        rows.append({"period": brk["period"], "start": brk["start"],
                     "n_days": brk["n_days"], "relative_pct": 100 * rel})
    return pd.DataFrame(rows)


# Call category names used in the code -> names shown to readers in figures.
CATEGORY_LABELS = {
    "noise": "Noise",
    "disturbance": "Disturbance",
    "domestic": "Domestic",
    "violent_crime": "Violent crime",
    "property_crime": "Property crime",
    "collision": "Collision",
    "traffic_parking": "Traffic and parking",
    "officer_stop": "Officer stop",
    "alarm_security": "Alarm and security",
    "suspicious_trespass": "Suspicious person or trespass",
    "welfare_mental_health": "Welfare and mental health",
    "911_unknown": "911 hang-up or unknown",
    "service_assist": "Service and assistance",
    "ordinance_misc_crime": "Ordinance and other crime",
    "other": "Other",
}


# Column names used in the code -> names shown to readers in tables.
READABLE_NAMES = {
    "treat_pct": "Campus area (%)",
    "control_pct": "Rest of city (%)",
    "relative_pct": "Campus vs. city (%)",
    "rel_pct": "Campus vs. city (%)",
    "ci_low": "95% CI low",
    "ci_high": "95% CI high",
    "p_value": "p-value",
    "n_days": "Days",
    "mean": "Calls per day",
    "sd": "SD",
    "se": "SE",
    "pct_vs_term": "vs. semester (%)",
    "campus_per_day": "Campus calls per semester day",
}


def readable(table):
    """Rename columns and period labels so a table is easy to read.

    For example "treat_pct" becomes "Campus area (%)" and "summer_break"
    becomes "Summer Break". Only used for display; saved files keep the
    original names.

    Parameters
    ----------
    table : pandas.DataFrame

    Returns
    -------
    pandas.DataFrame
        A renamed copy.
    """
    periods = {p: p.replace("_", " ").title() for p in PERIOD_ORDER}
    out = table.rename(columns=READABLE_NAMES).rename(index=periods)
    if isinstance(out.index, pd.CategoricalIndex):   # period index from groupby
        out.index = out.index.astype(str).map(lambda p: periods.get(p, p))
    return out


# ---------------------------------------------------------------------------
# Regression model
# ---------------------------------------------------------------------------

def fit_share_model(daily, treat_col, control_col, rhs, groups):
    """Binomial regression of the treated area's share of calls on each day.

    Each day, a call is either in the treated area (e.g. campus) or the control
    area (rest of city). Modeling this share removes anything that affects the
    whole city equally, such as holidays or weather. exp(coefficient) - 1 is the
    relative change in the treated area compared with the control area, the
    same quantity as relative_pct in compare_to_control.

    Standard errors are clustered by `groups` (e.g. each term or break), so
    days in the same summer are not treated as independent observations.

    Parameters
    ----------
    daily : pandas.DataFrame
        One row per day with the two count columns and the predictors.
    treat_col, control_col : str
        Daily counts in the treated and control areas.
    rhs : str
        Right-hand side of a patsy formula, e.g. "period + day_of_week".
    groups : str
        Column with a cluster id for each day, e.g. from academic_blocks.

    Returns
    -------
    pandas.DataFrame
        One row per model term: rel_pct (percent change), ci_low and ci_high
        (95% confidence interval, in percent), and p_value.
    """
    daily = daily[(daily[treat_col] + daily[control_col]) > 0]   # days with no calls carry no information
    y = daily[[treat_col, control_col]].to_numpy()                # (successes, failures)
    X = patsy.dmatrix(rhs, daily, return_type="dataframe")
    # t distribution instead of normal, since there are only ~30 clusters
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": daily[groups].to_numpy()}, use_t=True)

    ci = fit.conf_int()
    return pd.DataFrame({
        "rel_pct": 100 * (np.exp(fit.params) - 1),
        "ci_low": 100 * (np.exp(ci[0]) - 1),
        "ci_high": 100 * (np.exp(ci[1]) - 1),
        "p_value": fit.pvalues,
    })
