"""Unit tests for the use-of-force data preparation and analysis functions."""

import numpy as np
import pandas as pd
import pytest

import force


@pytest.fixture
def raw():
    return pd.DataFrame({
        "OccurredDate": ["2022-01-01", "2022-01-01", "2022-01-02", "2021-12-31", "2022-01-02", "invalid", "2022-01-01"],
        "NonBerkeley Address": [False, False, False, False, True, False, False],
        "Incident Number": ["A", "A", "B", "C", "D", "E", "A"],
        "Use of Force Number": [1, 2, 3, 4, 5, 6, 1],
        "Use of Force Level": ["Level 1", "Level 3", "Not Appl", "Level 1", "Level 2", "Level 1", "Level 1"],
        "Use of Force Type": ["X", "Y", "X", "X", "Y", "X", "X"],
    })


@pytest.fixture
def calendar():
    return pd.DataFrame({"date": pd.date_range("2022-01-01", periods=3),
                         "academic_period": ["academic_term", "winter_break", "winter_break"]})


@pytest.fixture
def cleaned(raw):
    return force.clean_force_records(force.filter_berkeley_records(force.filter_study_period(raw)))


@pytest.fixture
def daily(calendar):
    return calendar.assign(incident_count=[2, 1, 0])


def test_load_force_data(tmp_path, raw):
    path = tmp_path / "force.csv"
    raw.to_csv(path, index=False)
    pd.testing.assert_frame_equal(force.load_force_data(path), raw)


def test_filter_study_period(raw):
    result = force.filter_study_period(raw, "2022-01-01", "2022-01-02")
    assert len(result) == 5
    assert result["date"].min() == pd.Timestamp("2022-01-01")
    assert result["date"].max() == pd.Timestamp("2022-01-02")
    assert "date" not in raw


def test_filter_berkeley_records(raw):
    result = force.filter_berkeley_records(raw)
    assert len(result) == 6
    assert not result["NonBerkeley Address"].any()


def test_clean_force_records(cleaned):
    assert len(cleaned) == 3
    assert cleaned["force_level"].dropna().tolist() == [1, 3]
    assert cleaned["force_level"].isna().sum() == 1


def test_aggregate_force_incidents(cleaned):
    result = force.aggregate_force_incidents(cleaned).set_index("Incident Number")
    assert len(result) == 2
    assert result.loc["A", "max_force_level"] == 3
    assert result.loc["A", "record_count"] == 2
    assert pd.isna(result.loc["B", "max_force_level"])


def test_aggregate_rejects_inconsistent_dates(cleaned):
    data = cleaned.copy()
    data.loc[data.index[1], "date"] = pd.Timestamp("2022-01-02")
    with pytest.raises(ValueError, match="Inconsistent dates"):
        force.aggregate_force_incidents(data)


def test_aggregate_rejects_missing_id(cleaned):
    data = cleaned.copy()
    data.loc[data.index[0], "Incident Number"] = None
    with pytest.raises(ValueError, match="Missing incident numbers"):
        force.aggregate_force_incidents(data)


def test_load_calendar(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame({"date": ["2022-01-01", "2022-01-02", "2022-01-03"],
                  "period": ["fall_term", "spring_term", "winter_break"]}).to_csv(path, index=False)
    result = force.load_calendar(path)
    assert result["academic_period"].tolist() == ["academic_term", "academic_term", "winter_break"]
    assert pd.api.types.is_datetime64_any_dtype(result["date"])


def test_merge_academic_calendar(cleaned, calendar):
    result = force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar)
    assert result["academic_period"].tolist() == ["academic_term", "winter_break"]


def test_merge_rejects_unmatched_dates(cleaned, calendar):
    with pytest.raises(ValueError, match="could not be matched"):
        force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar.iloc[:1])


def test_daily_force_counts(cleaned, calendar):
    result = force.daily_force_counts(force.aggregate_force_incidents(cleaned), calendar)
    assert result["incident_count"].tolist() == [1, 1, 0]
    assert result["incident_count"].sum() == 2


def test_summarize_daily_rates(daily):
    result = force.summarize_daily_rates(daily, "academic_period")
    assert result.loc["winter_break", "total_days"] == 2
    assert result.loc["winter_break", "total_incidents"] == 1
    assert result.loc["winter_break", "daily_rate"] == 0.5


def test_frequency_by_period(daily):
    order = ["winter_break", "academic_term"]
    result = force.frequency_by_period(daily, order)
    assert result.index.tolist() == order
    assert result["total_incidents"].sum() == 3


def test_relative_frequency_change(daily):
    frequency = force.frequency_by_period(daily, ["academic_term", "winter_break"])
    result = force.relative_frequency_change(frequency)
    assert result["pct_change"].tolist() == [0, -75]
    assert "pct_change" not in frequency


def test_poisson_rate_intervals():
    frequency = pd.DataFrame({"total_incidents": [0, 4], "total_days": [2, 2]})
    result = force.poisson_rate_intervals(frequency)
    assert result.loc[0, "ci_lower"] == 0
    assert result.loc[0, "ci_upper"] == pytest.approx(-np.log(0.025) / 2)
    assert result.loc[1, "ci_lower"] < 2 < result.loc[1, "ci_upper"]


def test_frequency_by_year(daily):
    result = force.frequency_by_year(daily)
    assert result["year"].tolist() == [2022, 2022]
    assert result["total_incidents"].sum() == 3


def test_rate_ratio_intervals(daily):
    frequency = force.frequency_by_period(daily, ["academic_term", "winter_break"])
    result = force.rate_ratio_intervals(frequency)
    assert result.index.tolist() == ["winter_break"]
    assert result.iloc[0]["rate_ratio"] == 0.25
    assert result.iloc[0]["rr_lower"] < 0.25 < result.iloc[0]["rr_upper"]


def test_prepare_force_records(raw, cleaned, calendar):
    incidents = force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar)
    records = pd.concat([cleaned, cleaned.iloc[:1]], ignore_index=True)
    result = force.prepare_force_records(records, incidents)
    assert len(result) == 3
    assert result["Use of Force Number"].is_unique
    assert result["academic_period"].notna().all()


def test_force_level_counts(cleaned, calendar):
    incidents = force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar)
    result = force.force_level_counts(incidents, ["academic_term", "winter_break"])
    assert result.loc["academic_term", "Level 3"] == 1
    assert result.to_numpy().sum() == 1  # Missing maximum level is excluded.


def test_composition_percentages():
    counts = pd.DataFrame([[1, 3], [0, 0]])
    result = force.composition_percentages(counts)
    assert result.iloc[0].tolist() == [25, 75]
    assert result.iloc[1].isna().all()


def test_force_type_summary(cleaned):
    result = force.force_type_summary(cleaned)
    assert result.loc["X", "count"] == 2
    assert result["percentage"].sum() == pytest.approx(100)


def test_group_force_types(cleaned):
    result = force.group_force_types(cleaned, ["X"])
    assert result["force_type_group"].tolist() == ["X", "Other", "X"]
    assert "force_type_group" not in cleaned


def test_force_type_counts(cleaned, calendar):
    incidents = force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar)
    records = force.group_force_types(force.prepare_force_records(cleaned, incidents), ["X"])
    result = force.force_type_counts(records, ["X"], ["academic_term", "winter_break"])
    assert result.loc["academic_term"].tolist() == [1, 1]
    assert result.loc["winter_break"].tolist() == [1, 0]


def test_composition_change():
    percentages = pd.DataFrame({"X": [50, 75], "Other": [50, 25]}, index=["academic_term", "winter_break"])
    result = force.composition_change(percentages)
    assert result.loc["winter_break"].tolist() == [25, -25]


def test_add_temporal_variables(daily):
    result = force.add_temporal_variables(daily)
    assert result["day_of_week"].tolist() == ["Saturday", "Sunday", "Monday"]
    assert result["day_type"].tolist() == ["Weekend", "Weekend", "Weekday"]
    assert result["term_status"].tolist() == ["Academic Term", "Academic Break", "Academic Break"]
    assert result["day_of_week"].cat.ordered


def test_weekly_interaction_test():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-03", periods=112)
    data = pd.DataFrame({"date": dates,
                         "academic_period": np.repeat(["academic_term", "winter_break"], 56),
                         "incident_count": rng.poisson(3, len(dates))})
    reduced, full, statistic, df, p, dispersion = force.weekly_interaction_test(force.add_temporal_variables(data))
    assert reduced.converged and full.converged
    assert df == 6
    assert statistic == pytest.approx(2 * (full.llf - reduced.llf))
    assert statistic >= 0
    assert 0 <= p <= 1
    assert dispersion > 0


# Input validation and edge cases

def test_aggregate_rejects_missing_date(cleaned):
    data = cleaned.copy()
    data.loc[data.index[0], "date"] = pd.NaT
    with pytest.raises(ValueError, match="Missing incident dates"):
        force.aggregate_force_incidents(data)


def test_daily_counts_reject_duplicate_incidents(cleaned, calendar):
    incidents = force.aggregate_force_incidents(cleaned)
    incidents = pd.concat([incidents, incidents.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Incident numbers must be unique"):
        force.daily_force_counts(incidents, calendar)


def test_daily_counts_reject_unmatched_dates(cleaned, calendar):
    incidents = force.aggregate_force_incidents(cleaned)
    with pytest.raises(ValueError, match="Daily counts do not match"):
        force.daily_force_counts(incidents, calendar.iloc[:1])


@pytest.mark.parametrize("rate", [0, -1, np.nan])
def test_relative_change_rejects_invalid_baseline(daily, rate):
    frequency = force.frequency_by_period(daily, ["academic_term", "winter_break"])
    frequency.loc["academic_term", "daily_rate"] = rate
    with pytest.raises(ValueError, match="Baseline rate must be positive"):
        force.relative_frequency_change(frequency)


@pytest.mark.parametrize("alpha", [0, 1, -0.05, 1.05])
def test_poisson_intervals_reject_invalid_alpha(alpha):
    frequency = pd.DataFrame({"total_incidents": [4], "total_days": [2]})
    with pytest.raises(ValueError, match="Alpha must be between 0 and 1"):
        force.poisson_rate_intervals(frequency, alpha=alpha)


@pytest.mark.parametrize("days", [0, -1, np.nan])
def test_poisson_intervals_reject_invalid_days(days):
    frequency = pd.DataFrame({"total_incidents": [4], "total_days": [days]})
    with pytest.raises(ValueError, match="Observation days must be positive"):
        force.poisson_rate_intervals(frequency)


@pytest.mark.parametrize("count", [-1, 1.5, np.nan])
def test_poisson_intervals_reject_invalid_counts(count):
    frequency = pd.DataFrame({"total_incidents": [count], "total_days": [2]})
    with pytest.raises(ValueError, match="Incident counts must be nonnegative integers"):
        force.poisson_rate_intervals(frequency)


@pytest.mark.parametrize("column, value", [
    ("daily_rate", 0), ("daily_rate", -1), ("daily_rate", np.nan),
    ("total_incidents", 0), ("total_incidents", -1), ("total_incidents", np.nan),
])
def test_rate_ratio_rejects_invalid_inputs(daily, column, value):
    frequency = force.frequency_by_period(daily, ["academic_term", "winter_break"])
    frequency.loc["winter_break", column] = value
    with pytest.raises(ValueError, match="Rate ratios require positive rates and counts"):
        force.rate_ratio_intervals(frequency)


@pytest.mark.parametrize("column, value", [
    ("Incident Number", "B"),
    ("Use of Force Type", "Z"),
    ("Use of Force Level", "Level 4"),
])
def test_prepare_force_records_rejects_conflicts(cleaned, calendar, column, value):
    incidents = force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar)
    duplicate = cleaned.iloc[:1].copy()
    duplicate[column] = value
    records = pd.concat([cleaned, duplicate], ignore_index=True)
    with pytest.raises(ValueError, match="Conflicting values within force numbers"):
        force.prepare_force_records(records, incidents)


def test_prepare_force_records_rejects_unmatched_incidents(cleaned, calendar):
    incidents = force.merge_academic_calendar(force.aggregate_force_incidents(cleaned), calendar)
    with pytest.raises(ValueError, match="Unmatched force records"):
        force.prepare_force_records(cleaned, incidents.iloc[:1])


def test_group_force_types_rejects_missing_types(cleaned):
    data = cleaned.copy()
    data.loc[data.index[0], "Use of Force Type"] = None
    with pytest.raises(ValueError, match="Missing force types must be handled explicitly"):
        force.group_force_types(data, ["X"])
