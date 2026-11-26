"""
HeartCare-AI — Patient Records Management & Clinical Inspector
Developer & Owner: Ayush Anand
"""

import pandas as pd
import streamlit as st

from database import delete_patient, get_patient_by_id, get_patients_df, seed_demo_patients
from utils.theme import render_footer, render_hero, render_risk_pill, render_section_title

render_hero(
    badge="CLINICAL REGISTRY",
    title="Patient Records & Cohort Explorer",
    subtitle="Search, filter, inspect biomarker histories, export CSV cohorts, and manage patient records",
)

df = get_patients_df()

if df.empty:
    st.warning("The patient registry is currently empty.")
    if st.button("Load Sample Clinical Cohort", type="primary"):
        count = seed_demo_patients(force=True)
        st.success(f"Loaded {count} synthetic clinical patient records.")
        st.rerun()
    render_footer()
    st.stop()

# Filter Bar
render_section_title("Search & Multi-Attribute Filtering")
f1, f2, f3, f4 = st.columns(4)
with f1:
    search_q = st.text_input("Search ID / Name / City", placeholder="e.g., HC or Sharma")
with f2:
    risk_filter = st.selectbox("Risk Classification", ["All", "High Risk", "Low Risk", "Pending"])
with f3:
    gender_filter = st.selectbox("Sex", ["All", "Male", "Female", "Other"])
with f4:
    bg_options = ["All"] + sorted([bg for bg in df["blood_group"].dropna().unique().tolist() if bg])
    bg_filter = st.selectbox("Blood Group", bg_options)

filtered = df.copy()
if search_q.strip():
    q = search_q.strip()
    filtered = filtered[
        filtered["patient_id"].astype(str).str.contains(q, case=False, na=False)
        | filtered["full_name"].astype(str).str.contains(q, case=False, na=False)
        | filtered["city"].astype(str).str.contains(q, case=False, na=False)
    ]

if risk_filter == "Pending":
    filtered = filtered[filtered["prediction"].isna()]
elif risk_filter != "All":
    filtered = filtered[filtered["prediction"] == risk_filter]

if gender_filter != "All":
    filtered = filtered[filtered["gender"] == gender_filter]

if bg_filter != "All":
    filtered = filtered[filtered["blood_group"] == bg_filter]

# Summary metrics for filtered subset
m1, m2, m3, m4 = st.columns(4)
m1.metric("Matching Patients", len(filtered))
m2.metric("High Risk", int((filtered["prediction"] == "High Risk").sum()))
m3.metric("Low Risk", int((filtered["prediction"] == "Low Risk").sum()))
m4.metric("Pending", int(filtered["prediction"].isna().sum()))

render_section_title("Patient Cohort Table")
table_df = filtered[
    [
        "patient_id",
        "full_name",
        "gender",
        "age",
        "blood_group",
        "city",
        "prediction",
        "risk_probability",
        "confidence",
        "registration_date",
    ]
].copy()
table_df["prediction"] = table_df["prediction"].fillna("Pending")
table_df["risk_probability"] = table_df["risk_probability"].apply(lambda v: f"{v:.1f}%" if pd.notna(v) else "—")
table_df["confidence"] = table_df["confidence"].apply(lambda v: f"{v:.1f}%" if pd.notna(v) else "—")
table_df.columns = [
    "Patient ID", "Full Name", "Sex", "Age", "Blood", "City",
    "Risk Status", "Risk Prob", "Confidence", "Registered",
]
st.dataframe(table_df, use_container_width=True, hide_index=True)

exp_col, seed_col = st.columns([1, 1])
with exp_col:
    st.download_button(
        "⬇ Export Filtered Cohort (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="heartcare_patient_cohort.csv",
        mime="text/csv",
        use_container_width=True,
    )
with seed_col:
    if st.button("➕ Restore / Top-Up Demo Cohort", use_container_width=True):
        added = seed_demo_patients(force=True)
        if added:
            st.success(f"Added {added} sample clinical record(s).")
            st.rerun()
        else:
            st.info("All sample clinical records are already present.")

if filtered.empty:
    st.warning("No records match the current filters.")
    render_footer()
    st.stop()

render_section_title("Individual Patient Clinical Inspector")
pid_options = filtered["patient_id"].tolist()
name_lookup = dict(zip(filtered["patient_id"], filtered["full_name"]))
default_pid = st.session_state.get("selected_patient_id", pid_options[0])
if default_pid not in pid_options:
    default_pid = pid_options[0]

chosen_pid = st.selectbox(
    "Inspect Patient Record",
    options=pid_options,
    index=pid_options.index(default_pid),
    format_func=lambda pid: f"{name_lookup.get(pid, '')} ({pid})",
)
st.session_state["selected_patient_id"] = chosen_pid
patient = get_patient_by_id(chosen_pid)

c_info, c_bio, c_risk = st.columns(3)
with c_info:
    st.markdown("##### Demographics & Contact")
    st.write(f"**Patient ID:** `{patient['patient_id']}`")
    st.write(f"**Name:** {patient['full_name']}")
    st.write(f"**Age / Sex:** {patient['age']} yrs / {patient['gender']}")
    st.write(f"**Blood Group:** {patient['blood_group']}")
    st.write(f"**Phone:** {patient['mobile']}")
    st.write(f"**Location:** {patient.get('city') or 'N/A'}, {patient.get('state') or ''}")
    st.write(f"**Emergency:** {patient.get('guardian_name')} ({patient.get('emergency_mobile')})")

with c_bio:
    st.markdown("##### Vitals & Cardiac Biomarkers")
    st.write(f"**Vitals BP / HR:** {patient.get('blood_pressure') or 'N/A'} | {patient.get('heart_rate') or 'N/A'} bpm")
    st.write(f"**BMI:** {patient.get('bmi') or 'N/A'} ({patient.get('height')} cm, {patient.get('weight')} kg)")
    st.write(f"**Chest Pain:** {patient.get('cp') or 'Pending'}")
    st.write(f"**Cholesterol:** {patient.get('chol') or 'Pending'} mg/dl")
    st.write(f"**Max Heart Rate:** {patient.get('thalach') or 'Pending'} bpm")
    st.write(f"**Exercise Angina:** {patient.get('exang') or 'Pending'}")
    st.write(f"**Oldpeak / Vessels:** {patient.get('oldpeak') if pd.notna(patient.get('oldpeak')) else 'Pending'} / {patient.get('ca') if pd.notna(patient.get('ca')) else 'Pending'}")

with c_risk:
    st.markdown("##### AI Risk & History")
    st.markdown(render_risk_pill(patient.get("prediction")), unsafe_allow_html=True)
    if pd.notna(patient.get("risk_probability")):
        st.metric("Disease Probability", f"{float(patient['risk_probability']):.1f}%")
    if pd.notna(patient.get("confidence")):
        st.progress(min(max(float(patient["confidence"]) / 100.0, 0.0), 1.0))
        st.caption(f"Confidence: {float(patient['confidence']):.2f}%")
    st.write(f"**Diabetes / Smoke:** {patient.get('diabetes')} / {patient.get('smoking')}")
    st.write(f"**Family History:** {patient.get('family_history')}")
    st.write(f"**Complaint:** {patient.get('chief_complaint') or 'None'}")

# Patient Actions
st.markdown("")
a1, a2, a3 = st.columns(3)
with a1:
    if st.button("🫀 Screen / Re-Assess Patient", type="primary", use_container_width=True):
        st.switch_page("views/cardiac_screening.py")
with a2:
    if st.button("📄 Open PDF Report", use_container_width=True):
        st.switch_page("views/clinical_report.py")
with a3:
    confirm_del = st.checkbox("Confirm permanent delete", key=f"del_{chosen_pid}")
    if st.button("🗑 Delete Patient Record", use_container_width=True):
        if confirm_del:
            delete_patient(chosen_pid)
            st.success(f"Deleted patient {chosen_pid}.")
            st.rerun()
        else:
            st.warning("Check 'Confirm permanent delete' first.")

render_footer()
