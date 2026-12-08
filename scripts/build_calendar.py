"""Build a UC Berkeley academic calendar (2022-01-01 to 2025-12-31) from the
official Office of the Registrar PDFs:
https://registrar.berkeley.edu/calendars/academic-calendar/

Outputs
-------
uc_berkeley_semesters.csv : one row per semester with the key registrar dates.
uc_berkeley_daily_calendar.csv : one row per day with period labels.

Definitions
-----------
period (coarse, mutually exclusive):
    fall_term / spring_term  : "Semester Begins" .. "Semester Ends" (incl. move-in
                               week, RRR week, finals), excluding the breaks below
    thanksgiving_break       : Non-instructional Wednesday .. Sunday
    spring_break             : Saturday before Spring Recess .. Sunday after
    winter_break             : day after fall semester ends .. day before spring
                               semester begins
    summer_break             : day after spring semester ends .. day before fall
                               semester begins (summer sessions do run then)
phase (fine-grained, within terms): move_in_week, instruction, rrr_week, finals
in_session: True for fall_term / spring_term
is_campus_holiday: UC "Academic and Administrative Holiday" (the day campus is
                   closed; moved to a weekday when the holiday falls on a weekend)
is_public_holiday: the actual date of a US federal holiday, even on a weekend
"""
import sys
import pandas as pd

# Dates transcribed from the registrar PDFs (2021-22 .. 2025-26).
SEMESTERS = [
    # term, semester_begins, instruction_begins, rrr_start, finals_start, semester_ends, recess_or_thanksgiving_start (Mon of recess / non-instr. Wed)
    ("Fall 2021",   "2021-08-18", "2021-08-25", "2021-12-06", "2021-12-13", "2021-12-17", "2021-11-24"),
    ("Spring 2022", "2022-01-11", "2022-01-18", "2022-05-02", "2022-05-09", "2022-05-13", "2022-03-21"),
    ("Fall 2022",   "2022-08-17", "2022-08-24", "2022-12-05", "2022-12-12", "2022-12-16", "2022-11-23"),
    ("Spring 2023", "2023-01-10", "2023-01-17", "2023-05-01", "2023-05-08", "2023-05-12", "2023-03-27"),
    ("Fall 2023",   "2023-08-16", "2023-08-23", "2023-12-04", "2023-12-11", "2023-12-15", "2023-11-22"),
    ("Spring 2024", "2024-01-09", "2024-01-16", "2024-04-29", "2024-05-06", "2024-05-10", "2024-03-25"),
    ("Fall 2024",   "2024-08-21", "2024-08-28", "2024-12-09", "2024-12-16", "2024-12-20", "2024-11-27"),
    ("Spring 2025", "2025-01-14", "2025-01-21", "2025-05-05", "2025-05-12", "2025-05-16", "2025-03-24"),
    ("Fall 2025",   "2025-08-20", "2025-08-27", "2025-12-08", "2025-12-15", "2025-12-19", "2025-11-26"),
    ("Spring 2026", "2026-01-13", "2026-01-20", "2026-05-04", "2026-05-11", "2026-05-15", "2026-03-23"),
]

# "Academic and Administrative Holiday" dates in the window (from the same PDFs).
CAMPUS_HOLIDAYS = """
2022-01-17 2022-02-21 2022-03-25 2022-05-30 2022-06-20 2022-07-04 2022-09-05
2022-11-11 2022-11-24 2022-11-25 2022-12-23 2022-12-26 2022-12-30 2023-01-02
2023-01-16 2023-02-20 2023-03-31 2023-05-29 2023-06-19 2023-07-04 2023-09-04
2023-11-10 2023-11-23 2023-11-24 2023-12-25 2023-12-26 2024-01-01 2024-01-02
2024-01-15 2024-02-19 2024-03-29 2024-05-27 2024-06-19 2024-07-04 2024-09-02
2024-11-11 2024-11-28 2024-11-29 2024-12-24 2024-12-25 2024-12-31 2025-01-01
2025-01-20 2025-02-17 2025-03-28 2025-05-26 2025-06-19 2025-07-04 2025-09-01
2025-11-11 2025-11-27 2025-11-28 2025-12-24 2025-12-25 2025-12-31
""".split()

START, END = "2022-01-01", "2025-12-31"


def nth_weekday(year, month, weekday, n):
    """Date of the n-th given weekday (0=Mon) of a month; n=-1 for the last one."""
    days = pd.date_range(f"{year}-{month:02d}-01", periods=31, freq="D")
    days = days[(days.month == month) & (days.dayofweek == weekday)]
    return days[n]


def public_holidays(year):
    """Actual dates of the 10 US federal holidays (not moved for weekends)."""
    return pd.to_datetime([
        f"{year}-01-01",                 # New Year's Day
        nth_weekday(year, 1, 0, 2),      # Martin Luther King Jr. Day: 3rd Monday of Jan
        nth_weekday(year, 2, 0, 2),      # Presidents' Day: 3rd Monday of Feb
        nth_weekday(year, 5, 0, -1),     # Memorial Day: last Monday of May
        f"{year}-06-19",                 # Juneteenth
        f"{year}-07-04",                 # Independence Day
        nth_weekday(year, 9, 0, 0),      # Labor Day: 1st Monday of Sep
        f"{year}-11-11",                 # Veterans Day
        nth_weekday(year, 11, 3, 3),     # Thanksgiving: 4th Thursday of Nov
        f"{year}-12-25",                 # Christmas Day
    ])


def build(out_dir):
    sem = pd.DataFrame(SEMESTERS, columns=[
        "term", "semester_begins", "instruction_begins", "rrr_start",
        "finals_start", "semester_ends", "break_anchor"])
    for c in sem.columns[1:]:
        sem[c] = pd.to_datetime(sem[c])
    sem["season"] = sem.term.str.split().str[0].str.lower()

    days = pd.DataFrame({"date": pd.date_range("2021-08-01", "2026-06-30")})
    days["period"], days["phase"], days["term"] = None, None, None

    for _, s in sem.iterrows():
        inside = days.date.between(s.semester_begins, s.semester_ends)
        days.loc[inside, ["period", "term"]] = [f"{s.season}_term", s.term]
        days.loc[inside, "phase"] = "instruction"
        days.loc[days.date.between(s.semester_begins, s.instruction_begins - pd.Timedelta(days=1)), "phase"] = "move_in_week"
        days.loc[days.date.between(s.rrr_start, s.finals_start - pd.Timedelta(days=1)), "phase"] = "rrr_week"
        days.loc[days.date.between(s.finals_start, s.semester_ends), "phase"] = "finals"
        if s.season == "fall":   # Wed .. Sun of Thanksgiving week
            b0, b1, lab = s.break_anchor, s.break_anchor + pd.Timedelta(days=4), "thanksgiving_break"
        else:                    # Sat before .. Sun after Spring Recess
            b0, b1, lab = s.break_anchor - pd.Timedelta(days=2), s.break_anchor + pd.Timedelta(days=6), "spring_break"
        days.loc[days.date.between(b0, b1), ["period", "phase"]] = [lab, lab]

    # Gaps between semesters are winter (Dec/Jan) or summer breaks.
    gap = days.period.isna()
    days.loc[gap, "period"] = days.loc[gap, "date"].dt.month.map(lambda m: "winter_break" if m in (12, 1) else "summer_break")
    days.loc[gap, "phase"] = days.loc[gap, "period"]

    days["in_session"] = days.period.isin(["fall_term", "spring_term"])
    days["is_campus_holiday"] = days.date.isin(pd.to_datetime(CAMPUS_HOLIDAYS))
    all_public = pd.DatetimeIndex([]).append([public_holidays(y) for y in range(2021, 2027)])
    days["is_public_holiday"] = days.date.isin(all_public)
    days["day_of_week"] = days.date.dt.day_name()
    days["is_weekend"] = days.date.dt.dayofweek >= 5
    # Academic year label, e.g. "2022-23" for Aug 2022 .. Jul 2023
    y = days.date.dt.year - (days.date.dt.month < 8)
    days["academic_year"] = y.astype(str) + "-" + ((y + 1) % 100).astype(str).str.zfill(2)

    days = days[days.date.between(START, END)].reset_index(drop=True)

    # Sanity checks
    assert days.date.is_unique and len(days) == 1461
    assert days.period.notna().all()
    assert days.loc[days.is_campus_holiday].shape[0] == len(CAMPUS_HOLIDAYS)
    assert days.is_public_holiday.sum() == 10 * 4   # 10 holidays x 2022-2025
    assert not days.loc[days.date.dt.month.isin([6, 7]), "in_session"].any()

    sem_out = sem[(sem.semester_ends >= START) & (sem.semester_begins <= END)].drop(columns="break_anchor")
    sem_out.to_csv(f"{out_dir}/uc_berkeley_semesters.csv", index=False, date_format="%Y-%m-%d")
    days.to_csv(f"{out_dir}/uc_berkeley_daily_calendar.csv", index=False, date_format="%Y-%m-%d")
    return days


if __name__ == "__main__":
    d = build(sys.argv[1] if len(sys.argv) > 1 else ".")
    print(d.groupby(["academic_year", "period"]).size().unstack(fill_value=0))
    print(d.period.value_counts())
