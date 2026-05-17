"""Tests for data generation and loading module."""
import pytest
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import (
    generate_synthetic_data,
    load_data,
    save_to_csv,
    CONDITIONS,
    SERVICES,
    PROVIDERS,
    CONDITION_SERVICE_MAP,
    SPECIALTY_SERVICE_MAP,
)


class TestDataGeneration:
    def test_default_100_patients(self):
        df = generate_synthetic_data()
        assert len(df) == 100

    def test_custom_count(self):
        df = generate_synthetic_data(n_patients=50)
        assert len(df) == 50

    def test_required_columns(self):
        df = generate_synthetic_data()
        expected = [
            "patient_id", "patient_name", "age", "gender", "condition",
            "service_needed", "provider_id", "provider_name", "specialty",
            "rating", "match_score", "days_waiting", "zip_code",
            "insurance_type", "priority_level", "admission_date",
        ]
        assert list(df.columns) == expected

    def test_patient_id_format(self):
        df = generate_synthetic_data()
        assert df["patient_id"].iloc[0] == "P001"
        assert df["patient_id"].iloc[-1] == "P100"

    def test_age_range(self):
        df = generate_synthetic_data()
        assert df["age"].between(45, 95).all()

    def test_match_score_range(self):
        df = generate_synthetic_data()
        assert df["match_score"].between(0.5, 1.0).all()

    def test_rating_range(self):
        df = generate_synthetic_data()
        assert df["rating"].between(1.0, 5.0).all()

    def test_days_waiting_nonneg(self):
        df = generate_synthetic_data()
        assert (df["days_waiting"] >= 0).all()

    def test_gender_values(self):
        df = generate_synthetic_data()
        assert set(df["gender"].unique()).issubset({"Male", "Female", "Other"})

    def test_priority_values(self):
        df = generate_synthetic_data()
        assert set(df["priority_level"].unique()).issubset({"Low", "Medium", "High"})

    def test_insurance_values(self):
        df = generate_synthetic_data()
        valid = {"OHIP", "Private", "Veterans Affairs", "WSIB", "Self-Pay"}
        assert set(df["insurance_type"].unique()).issubset(valid)

    def test_condition_in_config(self):
        df = generate_synthetic_data()
        assert set(df["condition"].unique()).issubset(set(CONDITIONS))

    def test_service_in_config(self):
        df = generate_synthetic_data()
        assert set(df["service_needed"].unique()).issubset(set(SERVICES))

    def test_provider_in_config(self):
        df = generate_synthetic_data()
        valid_ids = {p[0] for p in PROVIDERS}
        assert set(df["provider_id"].unique()).issubset(valid_ids)

    def test_condition_service_map_valid(self):
        """All conditions map to services that exist in SERVICES."""
        for cond, svcs in CONDITION_SERVICE_MAP.items():
            assert cond in CONDITIONS
            for s in svcs:
                assert s in SERVICES

    def test_specialty_service_map_valid(self):
        """All specialty services exist in SERVICES."""
        for spec, svcs in SPECIALTY_SERVICE_MAP.items():
            for s in svcs:
                assert s in SERVICES

    def test_reproducible_with_seed(self):
        df1 = generate_synthetic_data(seed=42)
        df2 = generate_synthetic_data(seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_save_and_load_csv(self, tmp_path):
        df = generate_synthetic_data(n_patients=20)
        path = str(tmp_path / "test_data.csv")
        save_to_csv(df, path)
        assert os.path.exists(path)
        loaded = load_data(path)
        assert len(loaded) == 20
        assert "admission_date" in loaded.columns

    def test_load_data_datetime_column(self):
        df = load_data()
        assert pd.api.types.is_datetime64_any_dtype(df["admission_date"])
