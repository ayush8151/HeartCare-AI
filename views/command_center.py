"""
HeartCare-AI — Executive Clinical Command Center
Developer & Owner: Ayush Anand
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import get_patients_df
from utils.theme import (
    render_footer,
    render_hero,
    render_kpi_card,
    render_section_title,
)

render_hero(
    badge="CLINICAL COMMAND CENTER",
    title="HeartCare-AI",
    subtitle="Next-Generation Cardiac Risk Stratification, Explainable AI & Patient Intelligence — Developed by Ayush Anand",
)

df = get_patients_df()

total_patients = len(df)
high_risk = int((df["prediction"] == "High Risk").sum()) if total_patients else 0
low_risk = int((df["prediction"] == "Low Risk").sum()) if total_patients else 0
pending = int(df["prediction"].isna().sum()) if total_patients else 0

avg_prob = (
    round(float(df["risk_probability"].dropna().mean()), 1)
    if total_patients and df["risk_probability"].notna().any()
    else 0.0
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Total Patients", f"{total_patients}", "Active clinical registry", "#14B8A6")
with k2:
    pct_high = round((high_risk / total_patients) * 100, 1) if total_patients else 0.0
    render_kpi_card("High Risk Cohort", f"{high_risk}", f"{pct_high}% of registered patients", "#F43F5E")
with k3:
    render_kpi_card("Low Risk Cohort", f"{low_risk}", f"{pending} pending screening", "#10B981")
with k4:
    render_kpi_card("Mean Risk Score", f"{avg_prob}%", "Cohort disease probability", "#38BDF8")

st.markdown("")

# Quick Action Launchpad
render_section_title("Quick Clinical Workflows")
qa1, qa2, qa3, qa4 = st.columns(4)
with qa1:
    if st.button("📝 Register Patient", type="primary", use_container_width=True):
        st.switch_page("views/patient_intake.py")
with qa2:
    if st.button("🫀 Run AI Screening", use_container_width=True):
        st.switch_page("views/cardiac_screening.py")
with qa3:
    if st.button("🗂️ Explore Records", use_container_width=True):
        st.switch_page("views/patient_records.py")
with qa4:
    if st.button("📄 Generate PDF Report", use_container_width=True):
        st.switch_page("views/clinical_report.py")

render_section_title("Cohort Risk Analytics")

if df.empty:
    st.info("No patients in the database yet. Register a patient or load sample records from Patient Records.")
else:
    c_left, c_right = st.columns([1, 1.4])

    with c_left:
        st.markdown("##### Risk Stratification Breakdown")
        donut_df = pd.DataFrame(
            {
                "Status": ["High Risk", "Low Risk", "Pending"],
                "Count": [high_risk, low_risk, pending],
            }
        )
        fig_donut = px.pie(
            donut_df,
            names="Status",
            values="Count",
            hole=0.58,
            color="Status",
            color_discrete_map={
                "High Risk": "#F43F5E",
                "Low Risk": "#10B981",
                "Pending": "#F59E0B",
            },
        )
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            margin=dict(t=15, b=15, l=10, r=10),
            height=320,
            legend=dict(orientation="h", y=-0.12, x=0.12),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with c_right:
        st.markdown("##### Age vs. Max Heart Rate (Clinical Risk Scatter)")
        assessed_df = df.dropna(subset=["thalach", "age"]).copy()
        if not assessed_df.empty:
            assessed_df["status"] = assessed_df["prediction"].fillna("Pending")
            assessed_df["chol_size"] = assessed_df["chol"].fillna(200).clip(lower=140, upper=360)
            fig_scatter = px.scatter(
                assessed_df,
                x="age",
                y="thalach",
                color="status",
                size="chol_size",
                hover_name="full_name",
                hover_data={"age": True, "thalach": True, "chol": True, "risk_probability": True, "chol_size": False},
                color_discrete_map={
                    "High Risk": "#F43F5E",
                    "Low Risk": "#10B981",
                    "Pending": "#F59E0B",
                },
                labels={"age": "Age (years)", "thalach": "Max Heart Rate (bpm)", "status": "Risk Status"},
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(19,29,49,0.5)",
                font=dict(color="#E2E8F0"),
                margin=dict(t=15, b=15, l=10, r=10),
                height=320,
                xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Complete at least one cardiac screening to visualize biomarker correlations.")

    c2_left, c2_right = st.columns(2)
    with c2_left:
        st.markdown("##### Comorbidity & Lifestyle Risk Prevalence")
        factors = {
            "Diabetes": int((df["diabetes"] == "Yes").sum()),
            "Smoking": int((df["smoking"] == "Yes").sum()),
            "Family History": int((df["family_history"] == "Yes").sum()),
            "Exercise Angina": int((df["exang"] == "Yes").sum()),
            "Fasting Sugar >120": int((df["fbs"] == "Yes").sum()),
        }
        fac_df = pd.DataFrame(
            {"Factor": list(factors.keys()), "Patients": list(factors.values())}
        ).sort_values("Patients", ascending=True)
        fig_bar = go.Figure(
            go.Bar(
                x=fac_df["Patients"],
                y=fac_df["Factor"],
                orientation="h",
                marker=dict(color="#14B8A6", line=dict(color="#5EEAD4", width=1)),
            )
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,29,49,0.5)",
            font=dict(color="#E2E8F0"),
            margin=dict(t=10, b=10, l=10, r=15),
            height=270,
            xaxis=dict(title="Patient Count", gridcolor="rgba(148,163,184,0.12)", dtick=1),
            yaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2_right:
        st.markdown("##### Priority Clinical Watchlist (Recent Screenings)")
        recent = df[
            [
                "patient_id",
                "full_name",
                "age",
                "gender",
                "prediction",
                "risk_probability",
                "registration_date",
            ]
        ].head(8).copy()
        recent["prediction"] = recent["prediction"].fillna("Pending")
        recent["risk_probability"] = recent["risk_probability"].apply(
            lambda v: f"{v:.1f}%" if pd.notna(v) else "—"
        )
        recent.columns = ["Patient ID", "Name", "Age", "Sex", "Status", "Risk Prob", "Registered"]
        st.dataframe(recent, use_container_width=True, hide_index=True, height=270)

render_section_title("Preventive Cardiology & Emergency Guidelines")
g1, g2 = st.columns([1.4, 1])
with g1:
    st.info(
        "**Clinical Decision Support Notice:** HeartCare-AI combines ensemble machine learning with "
        "local feature-attribution explainability (XAI) to assist risk triage. All predictions must be "
        "validated by a licensed cardiologist alongside ECG, imaging, and clinical history."
    )
with g2:
    e1, e2, e3 = st.columns(3)
    with e1:
        st.metric("Ambulance", "108")
    with e2:
        st.metric("Emergency", "112")
    with e3:
        st.metric("Cardiac Care", "24×7")

render_footer()
