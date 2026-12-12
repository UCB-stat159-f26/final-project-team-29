"""Tests for calls.py. Run with: pytest tests/"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import calls  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


# ---------- fixtures ----------
@pytest.fixture
def calendar():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-03-01", "2024-03-02", "2024-03-25", "2024-03-26"]),
        "period": pd.Categorical(["spring_term", "spring_term", "spring_break", "spring_break"],
                                 categories=calls.PERIOD_ORDER),
        "in_session": [True, True, False, False],
        "day_of_week": ["Friday", "Saturday", "Monday", "Tuesday"],
    })


@pytest.fixture
def csv_path(tmp_path):
    df = pd.DataFrame({
        "Incident_Number": ["2024-1", "2024-2", "2024-3", "2024-4"],
        "CreateDatetime": ["2024-03-01 23:10:00", "2024-03-01 01:00:00",
                           "2024-03-02 12:00:00", "2024-03-25 23:59:59"],
        "Call_Type": ["CFS 415E - Noise Disturbance", "CFS 484 - Theft",
                      "CFS 415E - Noise Disturbance", "A4TECH"],
        "Source": ["Telephone", "Officer Initiated", "911 Call", "Telephone"],
        "ZIP_Code": [94704, 94702, None, 94720],
    })
    p = tmp_path / "calls.csv.gz"
    df.to_csv(p, index=False, compression="gzip")
    return p


# ---------- parse_call_code / categorize_call_type ----------
@pytest.mark.parametrize("raw,code", [
    ("CFS 415E - Noise Disturbance", "415E"),
    ("CFS 530 5 - Identity Theft", "530 5"),
    ("VREL - Vehicle Release", "VREL"),
    ("A4TECH", "A4TECH"),
    (None, None),
    (np.nan, None),
])
def test_parse_call_code(raw, code):
    assert calls.parse_call_code(raw) == code


@pytest.mark.parametrize("raw,cat", [
    ("CFS 415E - Noise Disturbance", "noise"),
    ("CFS 415 - Disturbance", "disturbance"),
    ("CFS 20002 - Hit & Run Prop.", "collision"),
    ("CFS PRKVIO - Parking Violation", "traffic_parking"),
    ("CFS 459A - Auto Burglary", "property_crime"),
    ("CFS T - Traffic Stop", "officer_stop"),
    ("CFS 1042 - Welfare Check", "welfare_mental_health"),
    ("CFS ZZZ - Made Up", "other"),
    (None, "missing"),
])
def test_categorize_call_type(raw, cat):
    assert calls.categorize_call_type(raw) == cat


@pytest.mark.parametrize("source,who", [
    ("911 Call", "public"),
    ("OnLine", "public"),
    ("Officer Initiated", "officer"),
    ("CHP Transfer", "other"),
    (None, "other"),
])
def test_call_initiator(source, who):
    assert calls.call_initiator(source) == who


def test_categories_do_not_overlap():
    # each code should belong to exactly one category
    codes = [c for cs in calls.CALL_CATEGORIES.values() for c in cs]
    assert len(codes) == len(set(codes))


# ---------- load_calls ----------
def test_load_calls_columns(csv_path):
    df = calls.load_calls(csv_path)
    assert len(df) == 4
    assert df.loc[0, "hour"] == 23
    assert df.loc[0, "date"] == pd.Timestamp("2024-03-01")
    assert df["initiator"].tolist() == ["public", "officer", "public", "public"]
    # missing ZIP must not count as campus
    assert df["campus_area"].tolist() == [True, False, False, True]
    assert df.loc[3, "category"] == "other"


# ---------- daily_counts ----------
def test_daily_counts_fills_zero_days(csv_path, calendar):
    df = calls.load_calls(csv_path)
    daily = calls.daily_counts(df, calendar)
    assert daily["n_calls"].tolist() == [2, 1, 1, 0]
    assert len(daily) == len(calendar)


def test_daily_counts_with_mask(csv_path, calendar):
    df = calls.load_calls(csv_path)
    daily = calls.daily_counts(df, calendar, mask=df.category.eq("noise"), name="noise")
    assert daily["noise"].tolist() == [1, 1, 0, 0]


# ---------- period_summary ----------
def test_period_summary(calendar):
    daily = calendar.assign(n_calls=[10, 20, 3, 5])
    s = calls.period_summary(daily)
    assert s.loc["spring_term", "mean"] == 15
    assert s.loc["spring_break", "n_days"] == 2
    assert s.loc["spring_break", "pct_vs_term"] == pytest.approx(100 * (4 / 15 - 1))
    assert s.loc["spring_term", "se"] == pytest.approx(np.std([10, 20], ddof=1) / np.sqrt(2))


# ---------- composition / hourly ----------
def test_composition_rows_sum_to_one(csv_path, calendar):
    comp = calls.composition_by_period(calls.load_calls(csv_path), calendar)
    np.testing.assert_allclose(comp.sum(axis=1), 1.0)
    assert comp.loc["spring_term", "noise"] == pytest.approx(2 / 3)


def test_hourly_profile_shape(csv_path, calendar):
    prof = calls.hourly_profile(calls.load_calls(csv_path), calendar)
    assert prof.shape[0] == 24
    np.testing.assert_allclose(prof.sum(axis=0), 1.0)


def test_weekday_profile(csv_path, calendar):
    daily = calls.daily_counts(calls.load_calls(csv_path), calendar)
    prof = calls.weekday_profile(daily)
    assert prof.index.tolist() == calls.DAY_ORDER
    assert prof.loc["Friday", True] == 2      # two calls on Fri 2024-03-01
    assert prof.loc["Tuesday", False] == 0    # zero-call day still counted
    assert np.isnan(prof.loc["Sunday", True])  # no Sundays in the fixture


def test_compare_to_control():
    daily = pd.DataFrame({
        "period": ["fall_term", "fall_term", "summer_break"],
        "in_session": [True, True, False],
        "campus": [10, 10, 7],    # -30% in summer
        "rest": [20, 20, 18],     # -10% in summer
    })
    out = calls.compare_to_control(daily, "campus", "rest")
    assert out.loc["summer_break", "treat_pct"] == pytest.approx(-30)
    assert out.loc["summer_break", "control_pct"] == pytest.approx(-10)
    assert out.loc["summer_break", "relative_pct"] == pytest.approx(100 * (0.7 / 0.9 - 1))
    assert out.loc["fall_term", "relative_pct"] == pytest.approx(0)


def test_fit_share_model_recovers_effect():
    # simulate 400 days; on breaks the campus share of calls falls by 20% in odds
    rng = np.random.default_rng(0)
    on_break = np.repeat([False, True], 200)
    odds = np.where(on_break, 0.5 * 0.8, 0.5)
    total = rng.poisson(150, size=400)
    campus = rng.binomial(total, odds / (1 + odds))
    daily = pd.DataFrame({"campus": campus, "rest": total - campus, "on_break": on_break,
                          "block": np.arange(400) // 20})   # 20 blocks of 20 days

    out = calls.fit_share_model(daily, "campus", "rest", "on_break", groups="block")
    est = out.loc["on_break[T.True]"]
    assert est["ci_low"] < -20 < est["ci_high"]   # true value inside the 95% CI
    assert est["p_value"] < 0.01


def test_fit_share_model_drops_empty_days():
    daily = pd.DataFrame({"campus": [5, 0, 6, 3, 4, 7], "rest": [5, 0, 4, 7, 6, 3],
                          "x": [0, 1, 1, 0, 0, 1], "g": [1, 1, 2, 2, 3, 3]})
    out = calls.fit_share_model(daily, "campus", "rest", "x", groups="g")
    assert list(out.columns) == ["rel_pct", "ci_low", "ci_high", "p_value"]
    assert np.isfinite(out["rel_pct"]).all()


@pytest.fixture
def two_terms():
    # term (2 days) -> break (2 days) -> term (2 days) -> break (1 day)
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=7),
        "period": ["spring_term"] * 2 + ["spring_break"] * 2 + ["spring_term"] * 2 + ["summer_break"],
        "in_session": [True, True, False, False, True, True, False],
        "campus": [10, 10, 5, 5, 10, 10, 8],
        "rest": [20, 20, 20, 20, 20, 20, 10],
    })


def test_academic_blocks(two_terms):
    assert calls.academic_blocks(two_terms).tolist() == [1, 1, 2, 2, 3, 3, 4]


def test_break_by_break(two_terms):
    out = calls.break_by_break(two_terms, "campus", "rest")
    assert out["period"].tolist() == ["spring_break", "summer_break"]
    assert out["n_days"].tolist() == [2, 1]
    # spring break: campus -50%, rest 0% -> -50%; summer: campus -20%, rest -50% -> +60%
    assert out["relative_pct"].tolist() == pytest.approx([-50, 60])


def test_readable():
    t = pd.DataFrame({"treat_pct": [1.0], "relative_pct": [2.0]}, index=["summer_break"])
    out = calls.readable(t)
    assert list(out.columns) == ["Campus area (%)", "Campus vs. city (%)"]
    assert list(out.index) == ["Summer Break"]
    assert list(t.columns) == ["treat_pct", "relative_pct"]   # original unchanged


# ---------- real data (skipped if files absent) ----------
DATA = os.path.join(ROOT, "data/raw/calls_for_service_2022_2025.csv.gz")
CAL = os.path.join(ROOT, "data/calendar/uc_berkeley_daily_calendar.csv")


@pytest.mark.skipif(not (os.path.exists(DATA) and os.path.exists(CAL)), reason="data not downloaded")
def test_real_data_coverage():
    df = calls.load_calls(DATA)
    cal = calls.load_calendar(CAL)
    assert df["Incident_Number"].is_unique
    assert df["date"].min() >= pd.Timestamp("2022-01-01")
    assert df["date"].max() <= pd.Timestamp("2025-12-31")
    assert (calls.daily_counts(df, cal)["n_calls"] > 0).all()
    assert (df["category"] == "other").mean() < 0.01  # nearly all calls categorized


def test_every_category_has_a_label():
    for cat in calls.CALL_CATEGORIES:
        assert cat in calls.CATEGORY_LABELS

