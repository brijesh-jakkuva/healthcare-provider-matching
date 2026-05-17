"""Healthcare analytics: temporal trends, workload, wait times."""
import pandas as pd
import numpy as np
from typing import Tuple


def temporal_trend_analysis(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze admission trends over time.

    Returns
    -------
    weekly_admissions : DataFrame with week, count, cumulative
    monthly_by_condition : DataFrame with month, condition, count
    """
    tmp = df.copy()
    tmp["admission_date"] = pd.to_datetime(tmp["admission_date"])
    tmp["week"] = tmp["admission_date"].dt.isocalendar().week.astype(int)
    tmp["month"] = tmp["admission_date"].dt.to_period("M").astype(str)

    weekly = tmp.groupby("week").size().reset_index(name="admissions")
    weekly["cumulative"] = weekly["admissions"].cumsum()

    monthly_cond = (
        tmp.groupby(["month", "condition"])
        .size()
        .reset_index(name="count")
        .sort_values(["month", "count"], ascending=[True, False])
    )
    return weekly, monthly_cond


def provider_workload_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Detailed provider workload statistics."""
    stats = (
        df.groupby(["provider_id", "provider_name", "specialty", "rating"])
        .agg(
            total_patients=("patient_id", "count"),
            avg_match=("match_score", "mean"),
            avg_wait=("days_waiting", "mean"),
            max_wait=("days_waiting", "max"),
            high_priority=("priority_level", lambda x: (x == "High").sum()),
            conditions_treated=("condition", "nunique"),
            services_provided=("service_needed", "nunique"),
        )
        .reset_index()
        .sort_values("total_patients", ascending=False)
    )
    stats["workload_category"] = pd.cut(
        stats["total_patients"],
        bins=[0, 3, 6, 10, 100],
        labels=["Light", "Moderate", "Heavy", "Overloaded"],
    )
    return stats


def wait_time_analysis(df: pd.DataFrame) -> dict:
    """Compute wait time statistics overall and by segments."""
    overall = {
        "mean": round(df["days_waiting"].mean(), 1),
        "median": round(df["days_waiting"].median(), 1),
        "max": int(df["days_waiting"].max()),
        "p90": round(df["days_waiting"].quantile(0.9), 1),
    }
    by_condition = (
        df.groupby("condition")["days_waiting"]
        .mean()
        .round(1)
        .sort_values(ascending=False)
        .to_dict()
    )
    by_priority = (
        df.groupby("priority_level")["days_waiting"]
        .mean()
        .round(1)
        .to_dict()
    )
    by_insurance = (
        df.groupby("insurance_type")["days_waiting"]
        .mean()
        .round(1)
        .to_dict()
    )
    return {
        "overall": overall,
        "by_condition": by_condition,
        "by_priority": by_priority,
        "by_insurance": by_insurance,
    }


def condition_service_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulation of conditions vs services."""
    return pd.crosstab(df["condition"], df["service_needed"])


def insurance_coverage_stats(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Insurance distribution and priority breakdown."""
    dist = (
        df["insurance_type"]
        .value_counts()
        .reset_index()
        .rename(columns={"insurance_type": "type", "count": "count"})
    )
    priority_cross = pd.crosstab(df["insurance_type"], df["priority_level"])
    return dist, priority_cross


def bottleneck_analysis(df: pd.DataFrame) -> dict:
    """Identify system bottlenecks — where demand exceeds supply."""
    # Service demand vs provider supply
    service_demand = df.groupby("service_needed").agg(
        patients=("patient_id", "count"),
        avg_wait=("days_waiting", "mean"),
        high_priority=("priority_level", lambda x: (x == "High").sum()),
    ).reset_index()

    # Count providers capable of each service
    from data import SPECIALTY_SERVICE_MAP
    provider_counts = {}
    for _, row in df[["provider_id", "specialty"]].drop_duplicates().iterrows():
        for svc in SPECIALTY_SERVICE_MAP.get(row["specialty"], []):
            provider_counts[svc] = provider_counts.get(svc, 0) + 1

    service_demand["providers_available"] = service_demand["service_needed"].map(lambda x: provider_counts.get(x, 0))
    service_demand["patients_per_provider"] = service_demand.apply(
        lambda r: round(r["patients"] / max(r["providers_available"], 1), 1), axis=1
    )
    service_demand["bottleneck_risk"] = service_demand.apply(
        lambda r: "🔴 High" if r["patients_per_provider"] > 5 else "🟡 Medium" if r["patients_per_provider"] > 3 else "🟢 Low",
        axis=1,
    )
    return {
        "service_gaps": service_demand.sort_values("patients_per_provider", ascending=False),
        "worst_wait": service_demand.loc[service_demand["avg_wait"].idxmax()] if len(service_demand) > 0 else None,
    }


def cost_impact_analysis(df: pd.DataFrame) -> dict:
    """Estimate cost impact of wait times and matching inefficiencies."""
    # Assumed daily cost of delayed care per patient
    DAILY_DELAY_COST = 150  # $/day — hospital readmission, deterioration, etc.
    AVG_COST_PER_VISIT = 85  # $/visit — provider cost

    total_wait_days = int(df["days_waiting"].sum())
    delay_cost = total_wait_days * DAILY_DELAY_COST

    # Cost of poor matches (below 0.7 — likely rework/reassignment)
    poor_matches = df[df["match_score"] < 0.7]
    rework_cost = len(poor_matches) * AVG_COST_PER_VISIT * 0.3  # 30% rework overhead

    # Self-pay revenue risk
    self_pay = df[df["insurance_type"] == "Self-Pay"]
    revenue_at_risk = len(self_pay) * AVG_COST_PER_VISIT

    return {
        "total_delay_cost": delay_cost,
        "rework_cost": round(rework_cost),
        "revenue_at_risk": revenue_at_risk,
        "total_impact": delay_cost + round(rework_cost) + revenue_at_risk,
        "cost_per_patient": round((delay_cost + rework_cost) / max(len(df), 1)),
        "poor_match_count": len(poor_matches),
        "self_pay_count": len(self_pay),
        "daily_delay_cost": DAILY_DELAY_COST,
    }


def utilization_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Provider utilization rates and capacity recommendations."""
    workload = provider_workload_stats(df)
    # Assume ideal capacity is 5 patients per provider
    IDEAL_CAPACITY = 5
    workload["utilization_rate"] = (workload["total_patients"] / IDEAL_CAPACITY * 100).round(0)
    workload["capacity_status"] = workload["utilization_rate"].apply(
        lambda x: "Overloaded" if x > 120 else "Near Capacity" if x > 90 else "Optimal" if x > 50 else "Underutilized"
    )
    workload["recommended_action"] = workload["capacity_status"].map({
        "Overloaded": "Add provider / redistribute",
        "Near Capacity": "Monitor closely",
        "Optimal": "Maintain",
        "Underutilized": "Reassign or expand territory",
    })
    return workload


def summary_kpis(df: pd.DataFrame) -> dict:
    """Key performance indicators for dashboard."""
    return {
        "total_patients": len(df),
        "total_providers": df["provider_id"].nunique(),
        "avg_match_score": round(df["match_score"].mean(), 3),
        "avg_rating": round(df["rating"].mean(), 2),
        "avg_wait_days": round(df["days_waiting"].mean(), 1),
        "high_priority_count": int((df["priority_level"] == "High").sum()),
        "high_priority_pct": round((df["priority_level"] == "High").mean() * 100, 1),
        "excellent_matches": int((df["match_score"] >= 0.9).sum()),
        "conditions_count": df["condition"].nunique(),
        "services_count": df["service_needed"].nunique(),
    }
