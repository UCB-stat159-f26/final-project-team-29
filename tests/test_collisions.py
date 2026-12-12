"""Tests for collisions.py. Run with: pytest tests/
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from collisions import (  # noqa: E402
    check_local_time,
    classify_time_of_day,
    clean_collision_data,
    composition_by_period,
    daily_collision_counts,
    frequency_by_period,
    hourly_distribution,
    load_calendar,
    load_collision_data,
)


@pytest.fixture
def raw():
    return pd.DataFrame({
        "DateTime": ["1/2/2022 3:38:00 AM", "6/10/2022 6:19:00 PM",
                     "9/18/2022 1:38:00 AM", "1/2/2022 3:38:00 AM",
                     "5/5/2021 8:00:00 PM", None],
        "Date": ["2022-01-01", "2022-06-10", "2022-09-17", "2022-01-01",
                 "2021-05-05", None],
        "Time": ["19:38:00", "11:19:00", "18:38:00", "19:38:00", "13:00:00", None],
        "Hour": ["19", "11", "18", "19", "13", None],
        "PCF Category": ["Speed Laws", "Right of Way", None, "Speed Laws",
                         "Other", "Other"],
        "Injury Severity": ["No Injury", "Minor Injury", "Fatal", "No Injury",
                            "No Injury", "No Injury"],
        "ObjectId": ["1", "2", "3", "1", "4", "5"],
    })


@pytest.fixture
def calendar():
    return pd.DataFrame({
        "date": pd.date_range("2022-01-01", periods=6),
        "period_group": ["academic_term"] * 3 + ["summer_break"] * 2 + ["winter_break"],
    })


# --- load_collision_data ---

def test_load_strips_bom_and_standardizes(tmp_path):
    path = tmp_path / "c.csv"
    path.write_bytes("﻿DateTime,PCF Category,Day of Week\nx,y,z\n".encode("utf-8"))
    df = load_collision_data(str(path))
    assert list(df.columns) == ["DateTime", "PCF_Category", "Day_of_Week"]


# --- check_local_time ---

def test_check_local_time_detects_local(raw):
    res = check_local_time(raw)
    assert res["n_compared"] == 5
    assert res["share_match_local"] == 1.0
    assert res["share_match_utc"] == 0.0


def test_check_local_time_detects_utc_clock(raw):
    shifted = raw.copy()
    shifted["Date"] = ["2022-01-02", "2022-06-10", "2022-09-18", "2022-01-02",
                       "2021-05-05", None]
    shifted["Time"] = ["03:38:00", "18:19:00", "01:38:00", "03:38:00", "20:00:00", None]
    assert check_local_time(shifted)["share_match_utc"] == 1.0


# --- clean_collision_data ---

def test_clean_filters_dedups_and_drops_missing(raw):
    c = clean_collision_data(raw)
    assert c["object_id"].tolist() == [1, 2, 3]
    assert c["date"].min() >= pd.Timestamp("2022-01-01")


def test_clean_uses_local_date_and_hour(raw):
    c = clean_collision_data(raw).set_index("object_id")
    assert c.loc[1, "date"] == pd.Timestamp("2022-01-01")
    assert c.loc[1, "hour"] == 19
    assert c.loc[3, "day_of_week"] == "Saturday"
    assert bool(c.loc[3, "is_weekend"]) is True
    assert bool(c.loc[2, "is_weekend"]) is False


def test_clean_fills_missing_category(raw):
    c = clean_collision_data(raw).set_index("object_id")
    assert c.loc[3, "pcf_category"] == "Unknown"


def test_clean_hour_falls_back_to_hour_column(raw):
    raw.loc[1, "Time"] = None
    c = clean_collision_data(raw).set_index("object_id")
    assert c.loc[2, "hour"] == 11


# --- classify_time_of_day ---

def test_classify_time_of_day_blocks():
    h = pd.Series([0, 7, 9, 12, 17, 20, 23, pd.NA], dtype="Int64")
    assert classify_time_of_day(h).tolist() == [
        "Night", "AM rush", "AM rush", "Midday", "PM rush", "Evening", "Night", "Unknown"]


# --- daily_collision_counts ---

def test_daily_counts_include_zero_days(raw, calendar):
    d = daily_collision_counts(clean_collision_data(raw), calendar)
    assert len(d) == 6
    assert d["n_collisions"].tolist() == [1, 0, 0, 0, 0, 0]
    assert (d["n_collisions"] == 0).sum() == 5


def test_frequency_by_period_means_and_ratio(calendar):
    daily = calendar.assign(n_collisions=[2, 4, 0, 1, 1, 3])
    f = frequency_by_period(daily)
    assert list(f.index) == ["academic_term", "winter_break", "summer_break"]
    assert f.loc["academic_term", "mean_daily"] == pytest.approx(2.0)
    assert f.loc["summer_break", "mean_daily"] == pytest.approx(1.0)
    assert f.loc["summer_break", "rate_ratio"] == pytest.approx(0.5)
    assert f.loc["summer_break", "pct_change"] == pytest.approx(-50.0)
    assert f.loc["academic_term", "rate_ratio"] == pytest.approx(1.0)
    se = np.sqrt(1 / 2 + 1 / 6)
    assert f.loc["summer_break", "rr_low"] == pytest.approx(0.5 * np.exp(-1.96 * se))


# --- composition_by_period ---

def test_composition_columns_sum_to_100():
    df = pd.DataFrame({
        "pcf_category": ["A", "A", "B", "C", "A", "B"],
        "period_group": ["academic_term"] * 4 + ["summer_break"] * 2,
    })
    t = composition_by_period(df, "pcf_category", top_n=2)
    assert list(t.index) == ["A", "B", "All other"]
    assert np.allclose(t.sum(), 100)
    assert t.loc["A", "academic_term"] == pytest.approx(50.0)


def test_composition_respects_order():
    df = pd.DataFrame({"injury_severity": ["Fatal", "No Injury", "Odd"],
                       "period_group": ["academic_term"] * 3})
    t = composition_by_period(df, "injury_severity", order=["No Injury", "Fatal"])
    assert list(t.index) == ["No Injury", "Fatal", "Odd"]


def test_hourly_distribution_has_24_hours():
    df = pd.DataFrame({"hour": pd.array([0, 0, 23, pd.NA], dtype="Int64"),
                       "is_weekend": [True, False, False, True]})
    h = hourly_distribution(df)
    assert len(h) == 24 and h["pct"].sum() == pytest.approx(100)
    assert h.loc[0, "pct"] == pytest.approx(200 / 3)
    hb = hourly_distribution(df, by="is_weekend")
    assert np.allclose(hb.sum(), 100)


# --- load_calendar ---

def test_load_calendar_groups_terms(tmp_path):
    path = tmp_path / "cal.csv"
    pd.DataFrame({"date": ["2022-01-01", "2022-01-20", "2022-03-22"],
                  "period": ["winter_break", "spring_term", "spring_break"],
                  "is_weekend": ["True", "False", "False"]}).to_csv(path, index=False)
    cal = load_calendar(str(path))
    assert cal["period_group"].tolist() == ["winter_break", "academic_term", "spring_break"]
    assert cal["is_weekend"].dtype == bool
