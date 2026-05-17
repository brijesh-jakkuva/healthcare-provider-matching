"""Patient-provider matching engine with weighted multi-factor scoring."""
import pandas as pd
import numpy as np
from typing import Optional

# ── Weights ────────────────────────────────────────────────────────────────
WEIGHT_CONDITION_SERVICE = 0.30
WEIGHT_SPECIALTY_FIT = 0.25
WEIGHT_RATING = 0.20
WEIGHT_AVAILABILITY = 0.15
WEIGHT_INSURANCE = 0.10

# Insurance acceptance by provider specialty (simplified)
INSURANCE_ACCEPTANCE = {
    "OHIP": 0.95,
    "Private": 0.80,
    "Veterans Affairs": 0.70,
    "WSIB": 0.75,
    "Self-Pay": 1.0,
}


def _condition_service_score(condition: str, service: str, condition_service_map: dict) -> float:
    """Score how well a service addresses a condition (0-1)."""
    relevant = condition_service_map.get(condition, [])
    if service in relevant:
        return 1.0
    # partial credit for related services
    return 0.4


def _specialty_fit_score(specialty: str, service: str, specialty_service_map: dict) -> float:
    """Score how well provider specialty matches needed service (0-1)."""
    capable_services = specialty_service_map.get(specialty, [])
    if service in capable_services:
        return 1.0
    return 0.3


def _availability_score(days_waiting: int, max_wait: int = 30) -> float:
    """Inverse wait time score — lower wait = higher availability (0-1)."""
    return max(0.0, 1.0 - (days_waiting / max_wait))


def _insurance_score(insurance_type: str) -> float:
    """Insurance acceptance likelihood (0-1)."""
    return INSURANCE_ACCEPTANCE.get(insurance_type, 0.5)


def compute_match_score(
    condition: str,
    service_needed: str,
    specialty: str,
    rating: float,
    days_waiting: int,
    insurance_type: str,
    condition_service_map: dict,
    specialty_service_map: dict,
) -> float:
    """Compute weighted multi-factor match score."""
    cs = _condition_service_score(condition, service_needed, condition_service_map)
    sf = _specialty_fit_score(specialty, service_needed, specialty_service_map)
    rs = min(rating / 5.0, 1.0)
    av = _availability_score(days_waiting)
    ins = _insurance_score(insurance_type)

    score = (
        WEIGHT_CONDITION_SERVICE * cs
        + WEIGHT_SPECIALTY_FIT * sf
        + WEIGHT_RATING * rs
        + WEIGHT_AVAILABILITY * av
        + WEIGHT_INSURANCE * ins
    )
    return round(min(score, 1.0), 3)


def match_patient_to_providers(
    patient: dict,
    df: pd.DataFrame,
    condition_service_map: dict,
    specialty_service_map: dict,
    top_n: int = 5,
) -> pd.DataFrame:
    """Find top-N provider matches for a single patient.

    Parameters
    ----------
    patient : dict with keys: condition, service_needed, insurance_type, days_waiting
    df : full dataset DataFrame
    condition_service_map : condition -> [services]
    specialty_service_map : specialty -> [services]
    top_n : number of matches to return
    """
    # Filter providers who can provide the needed service
    eligible = df[df["service_needed"] == patient["service_needed"]].copy()
    if eligible.empty:
        # fallback: all providers
        eligible = df.copy()

    scores = []
    for _, row in eligible.iterrows():
        s = compute_match_score(
            condition=patient["condition"],
            service_needed=patient["service_needed"],
            specialty=row["specialty"],
            rating=row["rating"],
            days_waiting=row["days_waiting"],
            insurance_type=patient["insurance_type"],
            condition_service_map=condition_service_map,
            specialty_service_map=specialty_service_map,
        )
        scores.append(s)

    eligible = eligible.copy()
    eligible["computed_score"] = scores = np.array(scores)
    eligible = eligible.sort_values("computed_score", ascending=False).head(top_n)
    return eligible


def get_provider_workload(df: pd.DataFrame) -> pd.DataFrame:
    """Compute workload stats per provider."""
    workload = (
        df.groupby(["provider_id", "provider_name", "specialty", "rating"])
        .agg(
            patient_count=("patient_id", "count"),
            avg_match_score=("match_score", "mean"),
            avg_days_waiting=("days_waiting", "mean"),
            high_priority_count=("priority_level", lambda x: (x == "High").sum()),
        )
        .reset_index()
        .sort_values("patient_count", ascending=False)
    )
    return workload
