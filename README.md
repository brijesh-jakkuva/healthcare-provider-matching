# Healthcare Provider Matching System

## Overview
Interactive healthcare analytics dashboard for patient-to-provider matching in home care organizations. 100 synthetic patients, 24 providers, 18 conditions, 20 services.

**Built for healthcare analytics portfolio.**

## Screenshots

### Dashboard
![Dashboard](assets/01_dashboard.png)

### Matches
![Matches](assets/02_matches.png)

### Add Patient
![Add Patient](assets/03_add_patient.png)

### Analytics
![Analytics](assets/04_analytics.png)

### Trends
![Trends](assets/05_trends.png)

## Features
- **Patient-Provider Matching** — weighted multi-factor scoring (condition-service fit, specialty, rating, availability, insurance)
- **Interactive Dashboard** — filter by condition, service, insurance, priority, match score, wait time
- **Add Patient** — simulate matching for new patients with top-5 provider recommendations
- **Advanced Analytics** — wait times, insurance distribution, geographic analysis, condition-service matrix, provider performance
- **Temporal Trends** — weekly/monthly admission trends, cumulative tracking, admission heatmaps
- **Export** — CSV and JSON download for filtered data and summary reports

## Tech Stack
Streamlit · Pandas · Plotly · Python 3.12 · Docker · pytest

## Quick Start

### Local
```bash
cd healthcare_project
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```
App at http://localhost:8501

### Docker
```bash
docker-compose up --build
```

## Tests
```bash
python -m pytest tests/ -v -o "addopts="
```
62 tests covering data generation, matching engine, analytics functions.

## Project Structure
```
healthcare_project/
├── data/
│   └── patient_provider_data.csv       # 100 patients, auto-generated
├── src/
│   ├── app.py                          # Streamlit dashboard (5 tabs)
│   ├── data.py                         # Data generation + loading
│   ├── matching.py                     # Weighted matching engine
│   └── analytics.py                    # Temporal + workload analytics
├── tests/
│   ├── test_data.py                    # 22 tests
│   ├── test_matching.py                # 24 tests
│   └── test_analytics.py               # 16 tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Matching Algorithm
Weighted multi-factor scoring:
| Factor | Weight | Description |
|--------|--------|-------------|
| Condition-Service Fit | 0.30 | How well service addresses condition |
| Specialty Match | 0.25 | Provider specialty vs needed service |
| Provider Rating | 0.20 | Normalized 1-5 star rating |
| Availability | 0.15 | Inverse of days waiting |
| Insurance Compatibility | 0.10 | Insurance acceptance rate |

## Data Dictionary
| Field | Description |
|-------|-------------|
| patient_id | Unique ID (P001-P100) |
| patient_name | Full name |
| age | 45-95 |
| condition | 18 medical conditions |
| service_needed | 20 service types |
| provider_id | Unique provider ID |
| specialty | Provider specialty (18 types) |
| rating | 1-5 stars |
| match_score | Algorithm score 0-1 |
| days_waiting | Days waiting for service |
| zip_code | Toronto-area format |
| insurance_type | OHIP, Private, VA, WSIB, Self-Pay |
| priority_level | Low, Medium, High |
| admission_date | Feb-Apr 2026 |

## License
MIT. Synthetic data for demonstration only.
