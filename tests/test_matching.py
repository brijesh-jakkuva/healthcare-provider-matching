"""Tests for matching engine."""
import pytest
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import generate_synthetic_data, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP
from matching import (
    compute_match_score,
    match_patient_to_providers,
    get_provider_workload,
    _condition_service_score,
    _specialty_fit_score,
    _availability_score,
    _insurance_score,
)


@pytest.fixture
def df():
    return generate_synthetic_data(n_patients=50, seed=99)


class TestScoringFunctions:
    def test_condition_service_perfect_match(self):
        score = _condition_service_score("Dementia", "Personal Care", CONDITION_SERVICE_MAP)
        assert score == 1.0

    def test_condition_service_no_match(self):
        score = _condition_service_score("Dementia", "Dialysis Support", CONDITION_SERVICE_MAP)
        assert score == 0.4

    def test_specialty_fit_perfect(self):
        score = _specialty_fit_score("Nurse", "Medication Management", SPECIALTY_SERVICE_MAP)
        assert score == 1.0

    def test_specialty_fit_no_match(self):
        score = _specialty_fit_score("Companion", "Dialysis Support", SPECIALTY_SERVICE_MAP)
        assert score == 0.3

    def test_availability_zero_wait(self):
        assert _availability_score(0) == 1.0

    def test_availability_max_wait(self):
        assert _availability_score(30) == 0.0

    def test_availability_over_max(self):
        assert _availability_score(60) == 0.0

    def test_insurance_ohip(self):
        assert _insurance_score("OHIP") == 0.95

    def test_insurance_self_pay(self):
        assert _insurance_score("Self-Pay") == 1.0

    def test_insurance_unknown(self):
        assert _insurance_score("Unknown") == 0.5


class TestComputeMatchScore:
    def test_score_in_valid_range(self):
        score = compute_match_score(
            "Dementia", "Personal Care", "Personal Support Worker",
            4.8, 3, "OHIP", CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP,
        )
        assert 0.0 <= score <= 1.0

    def test_higher_rating_gives_higher_score(self):
        s1 = compute_match_score(
            "Dementia", "Personal Care", "Personal Support Worker",
            3.0, 5, "OHIP", CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP,
        )
        s2 = compute_match_score(
            "Dementia", "Personal Care", "Personal Support Worker",
            5.0, 5, "OHIP", CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP,
        )
        assert s2 > s1

    def test_lower_wait_gives_higher_score(self):
        s1 = compute_match_score(
            "Dementia", "Personal Care", "Personal Support Worker",
            4.5, 20, "OHIP", CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP,
        )
        s2 = compute_match_score(
            "Dementia", "Personal Care", "Personal Support Worker",
            4.5, 1, "OHIP", CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP,
        )
        assert s2 > s1


class TestMatchPatient:
    def test_returns_results(self, df):
        patient = {"condition": "Dementia", "service_needed": "Personal Care", "insurance_type": "OHIP", "days_waiting": 5}
        result = match_patient_to_providers(patient, df, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP, top_n=3)
        assert len(result) > 0
        assert len(result) <= 3

    def test_results_have_computed_score(self, df):
        patient = {"condition": "Diabetes", "service_needed": "Medication Management", "insurance_type": "OHIP", "days_waiting": 3}
        result = match_patient_to_providers(patient, df, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP)
        assert "computed_score" in result.columns

    def test_top_n_respected(self, df):
        patient = {"condition": "COPD", "service_needed": "Respiratory Therapy", "insurance_type": "Private", "days_waiting": 7}
        for n in [1, 3, 5]:
            result = match_patient_to_providers(patient, df, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP, top_n=n)
            assert len(result) <= n

    def test_scores_descending(self, df):
        patient = {"condition": "Arthritis", "service_needed": "Physical Therapy", "insurance_type": "OHIP", "days_waiting": 4}
        result = match_patient_to_providers(patient, df, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP, top_n=5)
        scores = result["computed_score"].tolist()
        assert scores == sorted(scores, reverse=True)


class TestProviderWorkload:
    def test_returns_dataframe(self, df):
        result = get_provider_workload(df)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, df):
        result = get_provider_workload(df)
        expected = ["provider_id", "provider_name", "specialty", "rating", "patient_count", "avg_match_score", "avg_days_waiting", "high_priority_count"]
        for col in expected:
            assert col in result.columns

    def test_patient_counts_sum_to_total(self, df):
        result = get_provider_workload(df)
        assert result["patient_count"].sum() == len(df)

    def test_sorted_by_count_desc(self, df):
        result = get_provider_workload(df)
        counts = result["patient_count"].tolist()
        assert counts == sorted(counts, reverse=True)
