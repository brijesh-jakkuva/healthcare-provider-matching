"""Healthcare data generation and loading module."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# ── Configuration ──────────────────────────────────────────────────────────

CONDITIONS = [
    "Dementia", "Diabetes", "Heart Failure", "Arthritis",
    "Stroke Rehabilitation", "COPD", "Hip Replacement", "Parkinson's",
    "Alzheimer's", "Multiple Sclerosis", "Breast Cancer", "Kidney Disease",
    "Osteoporosis", "Depression", "Lung Cancer", "Hypertension",
    "Atrial Fibrillation", "Wound Care Needs"
]

SERVICES = [
    "Personal Care", "Medication Management", "Nursing Care", "Physical Therapy",
    "Occupational Therapy", "Respiratory Therapy", "Post-Surgical Care",
    "Home Health Aide", "Companion Care", "Speech Therapy",
    "Palliative Care", "Dialysis Support", "Home Modification",
    "Oxygen Therapy", "Counseling", "IV Therapy", "Wound Care",
    "Social Work", "Nutrition Counseling", "Telehealth Monitoring"
]

SPECIALTY_SERVICE_MAP = {
    "Personal Support Worker": ["Personal Care", "Companion Care"],
    "Nurse": ["Medication Management", "Nursing Care", "Post-Surgical Care"],
    "Registered Nurse": ["Nursing Care", "IV Therapy", "Wound Care"],
    "Physical Therapist": ["Physical Therapy", "Post-Surgical Care"],
    "Occupational Therapist": ["Occupational Therapy", "Home Modification"],
    "Respiratory Therapist": ["Respiratory Therapy", "Oxygen Therapy"],
    "Nurse Practitioner": ["Nursing Care", "Palliative Care", "Medication Management"],
    "Home Health Aide": ["Home Health Aide", "Personal Care"],
    "Companion": ["Companion Care"],
    "Speech Therapist": ["Speech Therapy"],
    "Palliative Care Specialist": ["Palliative Care"],
    "Renal Nurse": ["Dialysis Support"],
    "Mental Health Counselor": ["Counseling"],
    "Wound Care Specialist": ["Wound Care"],
    "IV Therapy Nurse": ["IV Therapy"],
    "Social Worker": ["Social Work"],
    "Dietitian": ["Nutrition Counseling"],
    "Telehealth Nurse": ["Telehealth Monitoring"],
    "Cardiac Nurse": ["Nursing Care", "Medication Management"],
    "Oncology Nurse": ["Palliative Care", "IV Therapy"],
}

PROVIDERS = [
    ("PRV001", "Mary Johnson", "Personal Support Worker", 4.8),
    ("PRV002", "Robert Chen", "Nurse", 4.6),
    ("PRV003", "Sarah Wilson", "Registered Nurse", 4.9),
    ("PRV004", "David Brown", "Physical Therapist", 4.7),
    ("PRV005", "Lisa Davis", "Occupational Therapist", 4.5),
    ("PRV006", "Michael Lee", "Respiratory Therapist", 4.6),
    ("PRV007", "Jennifer Taylor", "Nurse Practitioner", 4.8),
    ("PRV008", "Christopher Clark", "Home Health Aide", 4.4),
    ("PRV009", "Amanda Lewis", "Companion", 4.7),
    ("PRV010", "Kevin Hall", "Speech Therapist", 4.5),
    ("PRV011", "David Wong", "Palliative Care Specialist", 4.9),
    ("PRV012", "Jennifer Smith", "Renal Nurse", 4.6),
    ("PRV013", "Robert Taylor", "Occupational Therapist", 4.3),
    ("PRV014", "Lisa Campbell", "Respiratory Therapist", 4.7),
    ("PRV015", "Michael Brown", "Mental Health Counselor", 4.4),
    ("PRV016", "Emily White", "Wound Care Specialist", 4.8),
    ("PRV017", "Angela Martinez", "IV Therapy Nurse", 4.9),
    ("PRV018", "James Garcia", "Social Worker", 4.5),
    ("PRV019", "Patricia Moore", "Dietitian", 4.6),
    ("PRV020", "Thomas Robinson", "Telehealth Nurse", 4.7),
    ("PRV021", "Linda Martinez", "Cardiac Nurse", 4.8),
    ("PRV022", "William Anderson", "Oncology Nurse", 4.9),
    ("PRV023", "Elizabeth Thomas", "Nurse", 4.4),
    ("PRV024", "Daniel Jackson", "Physical Therapist", 4.6),
    ("PRV025", "Barbara Harris", "Registered Nurse", 4.7),
]

CONDITION_SERVICE_MAP = {
    "Dementia": ["Personal Care", "Companion Care", "Home Health Aide"],
    "Diabetes": ["Medication Management", "Nursing Care", "Nutrition Counseling", "Wound Care"],
    "Heart Failure": ["Nursing Care", "Medication Management", "Telehealth Monitoring"],
    "Arthritis": ["Physical Therapy", "Occupational Therapy", "Home Modification"],
    "Stroke Rehabilitation": ["Physical Therapy", "Occupational Therapy", "Speech Therapy", "Nursing Care"],
    "COPD": ["Respiratory Therapy", "Oxygen Therapy", "Nursing Care"],
    "Hip Replacement": ["Post-Surgical Care", "Physical Therapy", "Nursing Care"],
    "Parkinson's": ["Physical Therapy", "Occupational Therapy", "Home Health Aide", "Speech Therapy"],
    "Alzheimer's": ["Personal Care", "Companion Care", "Home Health Aide"],
    "Multiple Sclerosis": ["Physical Therapy", "Occupational Therapy", "Speech Therapy", "Counseling"],
    "Breast Cancer": ["Palliative Care", "Nursing Care", "IV Therapy", "Counseling"],
    "Kidney Disease": ["Dialysis Support", "Nursing Care", "Nutrition Counseling"],
    "Osteoporosis": ["Home Modification", "Physical Therapy", "Nutrition Counseling"],
    "Depression": ["Counseling", "Social Work", "Telehealth Monitoring"],
    "Lung Cancer": ["Palliative Care", "Wound Care", "Respiratory Therapy"],
    "Hypertension": ["Medication Management", "Telehealth Monitoring", "Nursing Care"],
    "Atrial Fibrillation": ["Nursing Care", "Medication Management", "Telehealth Monitoring"],
    "Wound Care Needs": ["Wound Care", "Nursing Care", "IV Therapy"],
}

INSURANCE_TYPES = ["OHIP", "Private", "Veterans Affairs", "WSIB", "Self-Pay"]
PRIORITY_LEVELS = ["Low", "Medium", "High"]
GENDERS = ["Male", "Female", "Other"]

FIRST_NAMES_M = [
    "John", "Robert", "James", "William", "David", "Thomas", "Daniel", "Mark",
    "Paul", "George", "Frank", "Kevin", "Brian", "Edward", "Charles", "Patrick",
    "Henry", "Richard", "Joseph", "Peter", "Steven", "Anthony", "Roger", "Randy",
]
FIRST_NAMES_F = [
    "Mary", "Maria", "Linda", "Elizabeth", "Susan", "Sarah", "Lisa", "Patricia",
    "Jennifer", "Barbara", "Dorothy", "Nancy", "Carol", "Ruth", "Sharon", "Angela",
    "Catherine", "Brenda", "Diane", "Janet", "Helen", "Kimberly", "Amanda", "Emily",
]
LAST_NAMES = [
    "Smith", "Garcia", "Thompson", "Martinez", "Wilson", "Taylor", "Brown",
    "Davis", "Miller", "Anderson", "Wong", "Chen", "Lee", "Johnson", "Clark",
    "Lewis", "Hall", "Young", "King", "Wright", "Lopez", "Hill", "Green",
    "Adams", "Baker", "Nelson", "Carter", "Mitchell", "Perez", "Roberts",
    "White", "Harris", "Jackson", "Thomas", "Robinson", "Walker", "Allen",
]

ZIP_PREFIXES = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]


def generate_synthetic_data(n_patients: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic patient-provider matching dataset."""
    rng = np.random.RandomState(seed)
    rows = []
    base_date = datetime(2026, 2, 1)

    for i in range(1, n_patients + 1):
        patient_id = f"P{i:03d}"
        gender = rng.choice(GENDERS, p=[0.45, 0.45, 0.10])
        if gender == "Male":
            first = rng.choice(FIRST_NAMES_M)
        elif gender == "Female":
            first = rng.choice(FIRST_NAMES_F)
        else:
            first = rng.choice(FIRST_NAMES_M + FIRST_NAMES_F)
        last = rng.choice(LAST_NAMES)
        patient_name = f"{first} {last}"
        age = int(rng.normal(72, 10))
        age = max(45, min(95, age))

        condition = rng.choice(CONDITIONS)
        possible_services = CONDITION_SERVICE_MAP.get(condition, SERVICES)
        service_needed = rng.choice(possible_services)

        # pick provider whose specialty can handle this service
        eligible_providers = [
            p for p in PROVIDERS if service_needed in SPECIALTY_SERVICE_MAP.get(p[2], [])
        ]
        if not eligible_providers:
            eligible_providers = PROVIDERS
        provider = eligible_providers[rng.randint(len(eligible_providers))]

        provider_id, provider_name, specialty, rating = provider

        # match score: base + noise, higher when specialty aligns well
        base_score = 0.70 + (rating - 4.0) * 0.1
        noise = rng.normal(0, 0.06)
        match_score = round(min(0.97, max(0.55, base_score + noise)), 2)

        days_waiting = max(0, int(rng.exponential(5)))
        zip_code = f"{rng.choice(ZIP_PREFIXES)}{chr(rng.randint(65, 91))} {rng.randint(0, 9)}{chr(rng.randint(65, 91))}{rng.randint(0, 9)}"
        insurance_type = rng.choice(INSURANCE_TYPES, p=[0.45, 0.25, 0.10, 0.10, 0.10])
        priority_level = rng.choice(PRIORITY_LEVELS, p=[0.25, 0.45, 0.30])
        admission_date = base_date + timedelta(days=int(rng.uniform(0, 90)))

        rows.append({
            "patient_id": patient_id,
            "patient_name": patient_name,
            "age": age,
            "gender": gender,
            "condition": condition,
            "service_needed": service_needed,
            "provider_id": provider_id,
            "provider_name": provider_name,
            "specialty": specialty,
            "rating": rating,
            "match_score": match_score,
            "days_waiting": days_waiting,
            "zip_code": zip_code,
            "insurance_type": insurance_type,
            "priority_level": priority_level,
            "admission_date": admission_date.strftime("%Y-%m-%d"),
        })

    return pd.DataFrame(rows)


def load_data(csv_path: str = None) -> pd.DataFrame:
    """Load data from CSV or generate if not found."""
    if csv_path is None:
        csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "patient_provider_data.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_synthetic_data()
    df["admission_date"] = pd.to_datetime(df["admission_date"])
    return df


def save_to_csv(df: pd.DataFrame, csv_path: str = None) -> None:
    """Save dataframe to CSV."""
    if csv_path is None:
        csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "patient_provider_data.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    df = generate_synthetic_data()
    save_to_csv(df)
    print(f"Generated {len(df)} patient records with {df['provider_id'].nunique()} providers.")
    print(f"Conditions: {df['condition'].nunique()}, Services: {df['service_needed'].nunique()}")
    print(df.head())
