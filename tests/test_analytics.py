"""Tests for analytics module."""
import pytest
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import generate_synthetic_data
from analytics import (
    temporal_trend_analysis,
    provider_workload_stats,
    wait_time_analysis,
    condition_service_crosstab,
    insurance_coverage_stats,
    summary_kpis,
)


@pytest.fixture
def df():
    return generate_synthetic_data(n_patients=80, seed=77)


class TestTemporalTrends:
    def test_weekly_has_columns(self, df):
        weekly, _ = temporal_trend_analysis(df)
        assert set(weekly.columns) == {"week", "admissions", "cumulative"}

    def test_cumulative_monotonic(self, df):
        weekly, _ = temporal_trend_analysis(df)
        assert (weekly["cumulative"].diff().dropna() >= 0).all()

    def test_monthly_has_columns(self, df):
        _, monthly = temporal_trend_analysis(df)
        assert set(monthly.columns) == {"month", "condition", "count"}

    def test_total_admissions_match(self, df):
        weekly, _ = temporal_trend_analysis(df)
        assert weekly["admissions"].sum() == len(df)


class TestProviderWorkloadStats:
    def test_has_workload_category(self, df):
        result = provider_workload_stats(df)
        assert "workload_category" in result.columns

    def test_categories_valid(self, df):
        result = provider_workload_stats(df)
        valid = {"Light", "Moderate", "Heavy", "Overloaded", pd.NA}
        assert set(result["workload_category"].unique()).issubset(valid)

    def test_has_conditions_treated(self, df):
        result = provider_workload_stats(df)
        assert "conditions_treated" in result.columns
        assert (result["conditions_treated"] >= 1).all()


class TestWaitTimeAnalysis:
    def test_overall_keys(self, df):
        result = wait_time_analysis(df)
        assert set(result["overall"].keys()) == {"mean", "median", "max", "p90"}

    def test_mean_positive(self, df):
        result = wait_time_analysis(df)
        assert result["overall"]["mean"] >= 0

    def test_max_gte_mean(self, df):
        result = wait_time_analysis(df)
        assert result["overall"]["max"] >= result["overall"]["mean"]

    def test_by_condition_dict(self, df):
        result = wait_time_analysis(df)
        assert isinstance(result["by_condition"], dict)
        assert len(result["by_condition"]) > 0

    def test_by_priority_keys(self, df):
        result = wait_time_analysis(df)
        for key in ["Low", "Medium", "High"]:
            assert key in result["by_priority"]


class TestConditionServiceCrosstab:
    def test_squareish_matrix(self, df):
        ct = condition_service_crosstab(df)
        assert ct.shape[0] > 0
        assert ct.shape[1] > 0

    def test_values_nonneg(self, df):
        ct = condition_service_crosstab(df)
        assert (ct.values >= 0).all()

    def test_row_sum_equals_condition_count(self, df):
        ct = condition_service_crosstab(df)
        for condition in ct.index:
            row_sum = ct.loc[condition].sum()
            actual = len(df[df["condition"] == condition])
            assert row_sum == actual


class TestInsuranceCoverage:
    def test_dist_has_type_and_count(self, df):
        dist, _ = insurance_coverage_stats(df)
        assert set(dist.columns) == {"type", "count"}

    def test_counts_sum_to_total(self, df):
        dist, _ = insurance_coverage_stats(df)
        assert dist["count"].sum() == len(df)

    def test_priority_cross_rows_match_insurance(self, df):
        _, cross = insurance_coverage_stats(df)
        assert set(cross.index) == set(df["insurance_type"].unique())


class TestSummaryKpis:
    def test_all_keys_present(self, df):
        kpis = summary_kpis(df)
        expected = [
            "total_patients", "total_providers", "avg_match_score",
            "avg_rating", "avg_wait_days", "high_priority_count",
            "high_priority_pct", "excellent_matches", "conditions_count",
            "services_count",
        ]
        for key in expected:
            assert key in kpis

    def test_total_patients_matches(self, df):
        kpis = summary_kpis(df)
        assert kpis["total_patients"] == len(df)

    def test_high_priority_pct_in_range(self, df):
        kpis = summary_kpis(df)
        assert 0 <= kpis["high_priority_pct"] <= 100

    def test_excellent_matches_lte_total(self, df):
        kpis = summary_kpis(df)
        assert kpis["excellent_matches"] <= kpis["total_patients"]
