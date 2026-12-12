"""Tests for cross_dataset.py. Run with: pytest tests/"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cross_dataset as cross  # noqa: E402


# ---------- fixtures ----------

@pytest.fixture
def calendar():
    return pd.DataFrame({
        "date": pd.date_range("2024-03-01", periods=6),
        "period": [
            "spring_term",
            "spring_term",
            "spring_break",
            "spring_break",
            "spring_term",
            "spring_term",
        ],
        "day_of_week": [
            "Friday", "Saturday", "Sunday",
            "Monday", "Tuesday", "Wednesday",
        ],
        "is_public_holiday": [
            False, False, True, False, False, False,
        ],
    })


@pytest.fixture
def incident_datasets(calendar):
    calls = calendar[["date", "period"]].copy()
    force = calendar[["date", "period"]].copy()
    collisions = calendar[["date", "period"]].copy()

    calls["n_calls"] = [100, 100, 40, 60, 100, 100]
    force["incident_count"] = [2, 2, 0, 2, 2, 2]
    collisions["n_collisions"] = [4, 4, 0, 2, 4, 4]

    return calls, force, collisions


@pytest.fixture
def daily(calendar, incident_datasets):
    calls, force, collisions = incident_datasets

    combined = cross.combine_daily_counts(
        calls, force, collisions, calendar
    )

    return cross.add_period_group(combined)


# ---------- data preparation ----------

def test_validate_alignment(calendar, incident_datasets):
    calls, _, _ = incident_datasets

    cross.validate_alignment(calls, calendar)


def test_validate_alignment_date_mismatch(
    calendar, incident_datasets
):
    calls, _, _ = incident_datasets
    calls = calls.copy()

    calls.loc[0, "date"] = pd.Timestamp("2024-01-01")

    with pytest.raises(ValueError, match="date mismatch"):
        cross.validate_alignment(calls, calendar)


def test_validate_alignment_period_mismatch(
    calendar, incident_datasets
):
    calls, _, _ = incident_datasets
    calls = calls.copy()

    calls.loc[0, "period"] = "winter_break"

    with pytest.raises(ValueError, match="period mismatch"):
        cross.validate_alignment(calls, calendar)


def test_validate_alignment_duplicate_dates(
    calendar, incident_datasets
):
    calls, _, _ = incident_datasets

    duplicate_calendar = pd.concat(
        [calendar, calendar.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate dates"):
        cross.validate_alignment(calls, duplicate_calendar)


def test_combine_daily_counts(calendar, incident_datasets):
    calls, force, collisions = incident_datasets

    result = cross.combine_daily_counts(
        calls, force, collisions, calendar
    )

    assert len(result) == len(calendar)
    assert result["date"].is_unique
    assert result["date"].is_monotonic_increasing
    assert result[cross.COUNT_COLS].notna().all().all()

    assert result["n_calls"].sum() == 500
    assert result["n_force"].sum() == 10
    assert result["n_collisions"].sum() == 18


def test_combine_daily_counts_negative(
    calendar, incident_datasets
):
    calls, force, collisions = incident_datasets
    calls = calls.copy()

    calls.loc[0, "n_calls"] = -1

    with pytest.raises(ValueError, match="Negative"):
        cross.combine_daily_counts(
            calls, force, collisions, calendar
        )


def test_combine_daily_counts_missing(
    calendar, incident_datasets
):
    calls, force, collisions = incident_datasets
    calls = calls.copy()

    calls.loc[0, "n_calls"] = np.nan

    with pytest.raises(ValueError, match="Missing"):
        cross.combine_daily_counts(
            calls, force, collisions, calendar
        )


def test_add_period_group():
    data = pd.DataFrame({
        "period": [
            "fall_term",
            "spring_term",
            "thanksgiving_break",
            "winter_break",
            "spring_break",
            "summer_break",
        ]
    })

    result = cross.add_period_group(data)

    assert result["period_group"].tolist() == [
        "academic_term",
        "academic_term",
        "thanksgiving_break",
        "winter_break",
        "spring_break",
        "summer_break",
    ]

    assert "period_group" not in data.columns


# ---------- cross-dataset comparison ----------

def test_period_rates(daily):
    rates = cross.period_rates(daily)

    assert rates.index.tolist() == cross.PERIOD_ORDER

    np.testing.assert_allclose(
        rates.loc["academic_term"],
        [100, 2, 4],
    )

    np.testing.assert_allclose(
        rates.loc["spring_break"],
        [50, 1, 1],
    )


def test_percentage_changes(daily):
    rates = cross.period_rates(daily)
    changes = cross.percentage_changes(rates)

    np.testing.assert_allclose(
        changes.loc["academic_term"],
        [0, 0, 0],
    )

    np.testing.assert_allclose(
        changes.loc["spring_break"],
        [-50, -50, -75],
    )


def test_weekday_patterns(daily):
    weekday_rates, session_rates, weekday_index = (
        cross.weekday_patterns(daily)
    )

    assert len(weekday_rates) == 6

    np.testing.assert_allclose(
        session_rates.loc["Academic Term"],
        [100, 2, 4],
    )

    np.testing.assert_allclose(
        session_rates.loc["Academic Break"],
        [50, 1, 1],
    )

    term_index = weekday_index.loc[
        weekday_index["session_group"] == "Academic Term",
        cross.COUNT_COLS,
    ]

    np.testing.assert_allclose(
        term_index.to_numpy(),
        100,
    )

    break_index = weekday_index.loc[
        weekday_index["session_group"] == "Academic Break",
        cross.COUNT_COLS,
    ]

    np.testing.assert_allclose(
        break_index.mean(),
        [100, 100, 100],
    )


# ---------- annual robustness ----------

def test_annual_break_changes(daily):
    annual_rates, annual_changes = (
        cross.annual_break_changes(daily)
    )

    assert len(annual_changes) == 1
    assert annual_changes.iloc[0]["year"] == 2024
    assert annual_changes.iloc[0]["period_group"] == "spring_break"

    np.testing.assert_allclose(
        annual_changes[cross.COUNT_COLS].iloc[0].to_numpy(),
        [-50, -50, -75],
    )


def test_annual_consistency(daily):
    _, annual_changes = cross.annual_break_changes(daily)

    consistency = cross.annual_consistency(annual_changes)

    np.testing.assert_allclose(
        consistency.loc["Spring Break"],
        [1, 1, 1],
    )


# ---------- spring break transition ----------

def test_spring_break_windows(daily):
    dates, transition = cross.spring_break_windows(
        daily, window_days=2
    )

    assert dates.loc[2024, "n_days"] == 2
    assert len(transition) == 6
    assert transition["date"].is_unique

    assert transition["transition_period"].tolist() == [
        "Before Break",
        "Before Break",
        "Spring Break",
        "Spring Break",
        "After Break",
        "After Break",
    ]

    assert transition["relative_day"].tolist() == [
        -2, -1, 0, 1, 2, 3,
    ]


def test_spring_break_windows_invalid_window(daily):
    with pytest.raises(ValueError, match="positive"):
        cross.spring_break_windows(daily, window_days=0)


def test_spring_break_windows_no_break(daily):
    term_only = daily.loc[
        daily["period_group"] == "academic_term"
    ]

    with pytest.raises(ValueError, match="No spring break"):
        cross.spring_break_windows(term_only)


def test_spring_transition_rates(daily):
    _, transition = cross.spring_break_windows(
        daily, window_days=2
    )

    rates, baseline, changes = (
        cross.spring_transition_rates(transition)
    )

    assert rates.index.tolist() == cross.TRANSITION_ORDER

    np.testing.assert_allclose(
        baseline,
        [100, 2, 4],
    )

    np.testing.assert_allclose(
        changes.loc["Spring Break"],
        [-50, -50, -75],
    )

    np.testing.assert_allclose(
        changes.loc["Before Break"],
        [0, 0, 0],
    )

    np.testing.assert_allclose(
        changes.loc["After Break"],
        [0, 0, 0],
    )


def test_compare_spring_baselines(daily):
    _, transition = cross.spring_break_windows(
        daily, window_days=2
    )

    rates, baseline, _ = (
        cross.spring_transition_rates(transition)
    )

    comparison = cross.compare_spring_baselines(
        daily, rates, baseline
    )

    np.testing.assert_allclose(
        comparison["Full-term baseline (%)"],
        [-50, -50, -75],
    )

    np.testing.assert_allclose(
        comparison["Local baseline (%)"],
        [-50, -50, -75],
    )

    np.testing.assert_allclose(
        comparison["Difference (pp)"],
        [0, 0, 0],
    )


# ---------- public holiday sensitivity ----------

def test_holiday_summary(daily):
    summary = cross.holiday_summary(daily)

    spring = summary.loc["spring_break"]

    assert spring["total_days"] == 2
    assert spring["public_holidays"] == 1
    assert spring["remaining_days"] == 1
    assert spring["holiday_share_pct"] == pytest.approx(50)


def test_holiday_sensitivity(daily):
    rates, changes, comparison = (
        cross.holiday_sensitivity(daily)
    )

    np.testing.assert_allclose(
        rates.loc["spring_break"],
        [60, 2, 2],
    )

    np.testing.assert_allclose(
        changes.loc["spring_break"],
        [-40, 0, -50],
    )

    np.testing.assert_allclose(
        comparison["Full Sample"].loc["Spring Break"],
        [-50, -50, -75],
    )

    np.testing.assert_allclose(
        comparison["Difference (pp)"].loc["Spring Break"],
        [10, 50, 25],
    )