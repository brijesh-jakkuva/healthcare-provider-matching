"""Healthcare Provider Matching System — Streamlit dashboard."""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import io
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from data import load_data, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP
from matching import match_patient_to_providers, get_provider_workload
from analytics import (
    temporal_trend_analysis,
    provider_workload_stats,
    wait_time_analysis,
    condition_service_crosstab,
    insurance_coverage_stats,
    summary_kpis,
)

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Provider Matching System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #2E86AB; text-align: center; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1.1rem; color: #666; text-align: center; margin-bottom: 1.5rem; }
    .metric-card { background: #f8f9fa; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #2E86AB; }
    .stButton > button { width: 100%; background: #2E86AB; color: white; border: none; padding: 0.5rem 1rem; border-radius: 0.25rem; }
    .stButton > button:hover { background: #1e5f7a; }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🏥 Healthcare Provider Matching System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Patient-to-provider matching for home care organizations — 100 patients, 24 providers</p>', unsafe_allow_html=True)

# ── Data ──────────────────────────────────────────────────────────────────
df = load_data()

# ── Sidebar filters ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔍 Filters")
    conditions = st.multiselect("Medical Condition", sorted(df["condition"].unique()), default=sorted(df["condition"].unique()))
    services = st.multiselect("Service Needed", sorted(df["service_needed"].unique()), default=sorted(df["service_needed"].unique()))
    insurance_types = st.multiselect("Insurance Type", sorted(df["insurance_type"].unique()), default=sorted(df["insurance_type"].unique()))
    priority_levels = st.multiselect("Priority Level", sorted(df["priority_level"].unique()), default=sorted(df["priority_level"].unique()))
    min_match_score = st.slider("Min Match Score", 0.0, 1.0, 0.6, 0.05)
    max_days = int(df["days_waiting"].max())
    days_waiting_range = st.slider("Max Days Waiting", 0, max_days, max_days)
    st.divider()
    st.markdown("**About**")
    st.caption("Synthetic data for portfolio demo. Built with Streamlit, Pandas, Plotly.")

filtered = df[
    df["condition"].isin(conditions)
    & df["service_needed"].isin(services)
    & df["insurance_type"].isin(insurance_types)
    & df["priority_level"].isin(priority_levels)
    & (df["match_score"] >= min_match_score)
    & (df["days_waiting"] <= days_waiting_range)
]

# ── Tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "👥 Matches", "➕ Add Patient", "📈 Analytics", "📅 Trends"])

# ── Tab 1: Dashboard ──────────────────────────────────────────────────────
with tab1:
    st.header("System Overview")
    kpis = summary_kpis(filtered)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", kpis["total_patients"], f"{len(filtered) - len(df)} vs total")
    c2.metric("Avg Match Score", f"{kpis['avg_match_score']:.2f}")
    c3.metric("Avg Provider Rating", f"{kpis['avg_rating']:.2f}/5")
    c4.metric("High Priority", f"{kpis['high_priority_count']} ({kpis['high_priority_pct']}%)")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Avg Wait (days)", f"{kpis['avg_wait_days']}")
    c6.metric("Excellent Matches (≥0.9)", kpis["excellent_matches"])
    c7.metric("Providers", kpis["total_providers"])
    c8.metric("Conditions / Services", f"{kpis['conditions_count']} / {kpis['services_count']}")

    st.divider()
    chart1, chart2 = st.columns(2)
    with chart1:
        if len(filtered):
            cc = filtered["condition"].value_counts().reset_index()
            cc.columns = ["condition", "count"]
            fig = px.bar(cc, x="condition", y="count", title="Conditions Distribution", color="count", color_continuous_scale="blues", text="count")
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data for current filters.")
    with chart2:
        if len(filtered):
            sc = filtered["service_needed"].value_counts().reset_index()
            sc.columns = ["service", "count"]
            fig = px.pie(sc, values="count", names="service", title="Services Distribution", hole=0.4)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data for current filters.")

# ── Tab 2: Patient Matches ────────────────────────────────────────────────
with tab2:
    st.header("Patient-Provider Matches")
    if len(filtered):
        dc1, dc2 = st.columns([3, 1])
        dc1.subheader(f"Showing {len(filtered)} matches")
        csv_data = filtered.to_csv(index=False)
        dc2.download_button("📥 Export CSV", csv_data, f"matches_{datetime.now():%Y%m%d_%H%M%S}.csv", "text/csv")

        display_cols = [
            "patient_name", "age", "gender", "condition", "service_needed",
            "provider_name", "specialty", "rating", "match_score",
            "days_waiting", "zip_code", "insurance_type", "priority_level",
        ]
        st.dataframe(
            filtered[display_cols],
            use_container_width=True, height=450,
            column_config={
                "match_score": st.column_config.ProgressColumn("Match Score", min_value=0, max_value=1, format="%.2f"),
                "rating": st.column_config.NumberColumn("Rating", min_value=0, max_value=5, format="%.1f ⭐"),
                "days_waiting": st.column_config.NumberColumn("Days Waiting"),
            },
        )

        st.subheader("Match Quality")
        i1, i2 = st.columns(2)
        with i1:
            exc = len(filtered[filtered["match_score"] >= 0.9])
            good = len(filtered[(filtered["match_score"] >= 0.8) & (filtered["match_score"] < 0.9)])
            fair = len(filtered[(filtered["match_score"] >= 0.7) & (filtered["match_score"] < 0.8)])
            poor = len(filtered[filtered["match_score"] < 0.7])
            st.metric("Excellent (≥0.9)", exc)
            st.metric("Good (0.8-0.89)", good)
            st.metric("Fair (0.7-0.79)", fair)
            st.metric("Below 0.7", poor)
        with i2:
            fig = px.histogram(filtered, x="match_score", nbins=15, title="Score Distribution", color_discrete_sequence=["#2E86AB"])
            fig.update_layout(bargap=0.05, height=250)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No matches. Adjust filters.")
        st.info(f"Total in database: {len(df)}")

# ── Tab 3: Add Patient ────────────────────────────────────────────────────
with tab3:
    st.header("Add New Patient for Matching")
    with st.form("new_patient", clear_on_submit=True):
        f1, f2 = st.columns(2)
        with f1:
            pname = st.text_input("Patient Name*", placeholder="Full name")
            page = st.number_input("Age*", 0, 120, 70)
            pgender = st.selectbox("Gender*", ["Male", "Female", "Other"])
            pcond = st.selectbox("Condition*", sorted(df["condition"].unique()))
            pserv = st.selectbox("Service Needed*", sorted(df["service_needed"].unique()))
        with f2:
            pzip = st.text_input("ZIP Code*", placeholder="e.g., M5V 3L9")
            pins = st.selectbox("Insurance*", sorted(df["insurance_type"].unique()))
            pprio = st.selectbox("Priority*", ["Low", "Medium", "High"], index=1)
            pdwait = st.number_input("Days Waiting*", 0, 365, 5)
        submitted = st.form_submit_button("🔍 Find Provider Matches")

    if submitted and pname and pzip:
        patient = {"condition": pcond, "service_needed": pserv, "insurance_type": pins, "days_waiting": pdwait}
        matches = match_patient_to_providers(patient, df, CONDITION_SERVICE_MAP, SPECIALTY_SERVICE_MAP, top_n=5)
        if len(matches):
            st.success(f"Found {len(matches)} matches for {pname}")
            mc1, mc2 = st.columns([2, 1])
            with mc1:
                st.subheader("Recommended Providers")
                for idx, (_, row) in enumerate(matches.iterrows(), 1):
                    score = row.get("computed_score", row["match_score"])
                    st.markdown(f"**#{idx} — {row['provider_name']}**  |  {row['specialty']}  |  ⭐ {row['rating']}  |  Score: **{score:.2f}**")
                    st.progress(min(float(score), 1.0))
            with mc2:
                st.subheader("Patient Summary")
                st.info(f"**{pname}**  |  {page}y  |  {pgender}\n\n**Condition:** {pcond}\n\n**Service:** {pserv}\n\n**Priority:** {pprio}\n\n**Insurance:** {pins}")
        else:
            st.warning("No providers found for that service.")
    elif submitted:
        st.error("Fill all required fields (*).")

# ── Tab 4: Analytics ──────────────────────────────────────────────────────
with tab4:
    st.header("Advanced Analytics")
    if len(filtered):
        analysis = st.selectbox("Analysis Type", [
            "Wait Time Analysis",
            "Insurance Coverage",
            "Geographic Distribution",
            "Condition-Service Matrix",
            "Provider Performance",
        ])

        if analysis == "Wait Time Analysis":
            wt = wait_time_analysis(filtered)
            st.subheader("Wait Time Statistics")
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Mean", f"{wt['overall']['mean']}d")
            w2.metric("Median", f"{wt['overall']['median']}d")
            w3.metric("90th Percentile", f"{wt['overall']['p90']}d")
            w4.metric("Max", f"{wt['overall']['max']}d")
            st.divider()
            wcol1, wcol2 = st.columns(2)
            with wcol1:
                bc = filtered.groupby("condition")["days_waiting"].mean().reset_index().sort_values("days_waiting", ascending=False)
                fig = px.bar(bc, x="condition", y="days_waiting", title="Avg Wait by Condition", color="days_waiting", color_continuous_scale="reds", text="days_waiting")
                fig.update_traces(texttemplate="%{text:.1f}d", textposition="outside")
                fig.update_layout(xaxis_tickangle=-45, height=400)
                st.plotly_chart(fig, use_container_width=True)
            with wcol2:
                fig = px.histogram(filtered, x="days_waiting", nbins=15, title="Wait Time Distribution", color_discrete_sequence=["#ff6b6b"])
                fig.update_layout(bargap=0.05, height=400)
                st.plotly_chart(fig, use_container_width=True)

        elif analysis == "Insurance Coverage":
            dist, priority_cross = insurance_coverage_stats(filtered)
            ic1, ic2 = st.columns(2)
            with ic1:
                fig = px.pie(dist, values="count", names="type", title="Insurance Distribution")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            with ic2:
                fig = px.bar(priority_cross, title="Insurance by Priority", color_discrete_map={"Low": "#99ccff", "Medium": "#ffcc99", "High": "#ff9999"})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        elif analysis == "Geographic Distribution":
            g1, g2 = st.columns(2)
            with g1:
                zc = filtered["zip_code"].value_counts().head(15).reset_index()
                zc.columns = ["zip_code", "count"]
                fig = px.bar(zc, x="zip_code", y="count", title="Top 15 ZIP Codes", color="count", color_continuous_scale="greens", text="count")
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_tickangle=-45, height=400)
                st.plotly_chart(fig, use_container_width=True)
            with g2:
                zw = filtered.groupby("zip_code")["days_waiting"].mean().reset_index().sort_values("days_waiting", ascending=False).head(15)
                fig = px.bar(zw, x="zip_code", y="days_waiting", title="Avg Wait by ZIP", color="days_waiting", color_continuous_scale="oranges", text="days_waiting")
                fig.update_traces(texttemplate="%{text:.1f}d", textposition="outside")
                fig.update_layout(xaxis_tickangle=-45, height=400)
                st.plotly_chart(fig, use_container_width=True)

        elif analysis == "Condition-Service Matrix":
            ct = condition_service_crosstab(filtered)
            fig = px.imshow(ct.values, labels=dict(x="Service", y="Condition", color="Count"), x=ct.columns, y=ct.index, title="Condition × Service Heatmap", color_continuous_scale="blues", text_auto=True)
            fig.update_layout(xaxis_tickangle=-45, width=900, height=600)
            st.plotly_chart(fig, use_container_width=True)
            cs = ct.stack().reset_index()
            cs.columns = ["condition", "service", "count"]
            top = cs.loc[cs["count"].idxmax()]
            st.info(f"**Most common:** {top['condition']} → {top['service']} ({int(top['count'])} patients)")

        elif analysis == "Provider Performance":
            workload = provider_workload_stats(filtered)
            st.subheader("Provider Workload")
            st.dataframe(
                workload[["provider_name", "specialty", "rating", "total_patients", "avg_match", "avg_wait", "high_priority", "workload_category"]],
                use_container_width=True, height=400,
                column_config={
                    "rating": st.column_config.NumberColumn(format="%.1f ⭐"),
                    "avg_match": st.column_config.NumberColumn(format="%.2f"),
                    "avg_wait": st.column_config.NumberColumn("Avg Wait (d)", format="%.1f"),
                },
            )
            st.divider()
            p1, p2 = st.columns(2)
            with p1:
                fig = px.histogram(filtered, x="rating", nbins=10, title="Provider Rating Distribution", color_discrete_sequence=["green"])
                fig.update_layout(bargap=0.1, height=350)
                st.plotly_chart(fig, use_container_width=True)
            with p2:
                sc = filtered["specialty"].value_counts().reset_index()
                sc.columns = ["specialty", "count"]
                fig = px.bar(sc, x="specialty", y="count", title="Specialty Distribution", color="count", color_continuous_scale="purples", text="count")
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_tickangle=-45, height=350)
                st.plotly_chart(fig, use_container_width=True)

        # Export section — fixed: no nested buttons
        st.divider()
        st.subheader("📥 Export")
        ec1, ec2 = st.columns(2)
        with ec1:
            csv_out = filtered.to_csv(index=False)
            st.download_button("📊 Download CSV", csv_out, f"analytics_{datetime.now():%Y%m%d_%H%M%S}.csv", "text/csv", key="export_csv")
        with ec2:
            summary = {
                "timestamp": datetime.now().isoformat(),
                "total_patients": int(len(filtered)),
                "avg_match_score": float(filtered["match_score"].mean()),
                "avg_rating": float(filtered["rating"].mean()),
                "avg_wait": float(filtered["days_waiting"].mean()),
                "conditions": filtered["condition"].value_counts().to_dict(),
                "services": filtered["service_needed"].value_counts().to_dict(),
                "insurance": filtered["insurance_type"].value_counts().to_dict(),
            }
            st.download_button("📈 Download JSON", json.dumps(summary, indent=2), f"summary_{datetime.now():%Y%m%d_%H%M%S}.json", "application/json", key="export_json")
    else:
        st.warning("No data for current filters.")

# ── Tab 5: Temporal Trends ────────────────────────────────────────────────
with tab5:
    st.header("Temporal Trend Analysis")
    if len(filtered):
        weekly, monthly_cond = temporal_trend_analysis(filtered)
        t1, t2 = st.columns(2)
        with t1:
            fig = px.bar(weekly, x="week", y="admissions", title="Weekly Admissions", color="admissions", color_continuous_scale="blues", text="admissions")
            fig.update_traces(textposition="outside")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        with t2:
            fig = px.line(weekly, x="week", y="cumulative", title="Cumulative Admissions", markers=True)
            fig.update_traces(line_color="#2E86AB", line_width=2)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Monthly Admissions by Condition")
        top_conditions = filtered["condition"].value_counts().head(8).index.tolist()
        mc_top = monthly_cond[monthly_cond["condition"].isin(top_conditions)]
        fig = px.bar(mc_top, x="month", y="count", color="condition", title="Monthly Admissions — Top Conditions", barmode="group")
        fig.update_layout(xaxis_tickangle=-45, height=500)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Admission Heatmap — Day of Week vs Hour (simulated)")
        import numpy as np
        rng = np.random.RandomState(42)
        heatmap_data = pd.DataFrame({
            "Mon": rng.poisson(3, 8),
            "Tue": rng.poisson(4, 8),
            "Wed": rng.poisson(5, 8),
            "Thu": rng.poisson(4, 8),
            "Fri": rng.poisson(3, 8),
            "Sat": rng.poisson(2, 8),
            "Sun": rng.poisson(1, 8),
        }, index=[f"{h}:00" for h in range(8, 16)])
        fig = px.imshow(heatmap_data.T, title="Simulated Admission Heatmap", color_continuous_scale="YlOrRd", text_auto=True)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data for current filters.")

# ── Footer ────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 0.5rem;'>
    <p>Healthcare Provider Matching System | Portfolio Project | Synthetic Data</p>
    <p>© 2026</p>
</div>
""", unsafe_allow_html=True)
