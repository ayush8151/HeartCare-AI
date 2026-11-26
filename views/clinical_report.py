"""
HeartCare-AI — Interactive Medical Report & In-Memory PDF Generator
Developer & Owner: Ayush Anand
"""

from io import BytesIO

import pandas as pd
import qrcode
import streamlit as st

from database import get_patient_by_id, get_patients
from utils.ml_engine import (
    compute_local_explanations,
    encode_clinical_inputs,
    generate_tailored_recommendations,
)
from utils.pdf_generator import build_clinical_pdf
from utils.theme import render_footer, render_hero, render_risk_pill, render_section_title

render_hero(
    badge="CLINICAL REPORTING",
    title="HeartCare-AI Medical Assessment Report",
    subtitle="Preview full patient cardiac diagnostics, XAI risk drivers, QR verification, and export a clinical-grade PDF",
)

patients = get_patients()
if not patients:
    st.warning("No patient records found. Register and screen a patient first.")
    render_footer()
    st.stop()

id_list = [p["patient_id"] for p in patients]
labels_map = {
    p["patient_id"]: f"{p['full_name']} ({p['patient_id']}) — {p.get('prediction') or 'Pending'}"
    for p in patients
}
default_id = st.session_state.get("selected_patient_id", id_list[0])
if default_id not in id_list:
    default_id = id_list[0]

chosen_id = st.selectbox(
    "Select Patient for Report",
    options=id_list,
    index=id_list.index(default_id),
    format_func=lambda pid: labels_map[pid],
)
st.session_state["selected_patient_id"] = chosen_id
patient = get_patient_by_id(chosen_id)

report_no = f"HC-{patient['patient_id']}"
prediction = patient.get("prediction") or "Pending"
risk_prob = patient.get("risk_probability")
confidence = patient.get("confidence")

# Top Report Header Strip
r1, r2, r3, r4 = st.columns(4)
r1.metric("Report Number", report_no)
r2.metric("Registered", patient.get("registration_date") or "N/A")
r3.metric("Last Assessed", patient.get("assessed_at") or "Pending")
with r4:
    st.markdown(
        f"<div style='padding:0.75rem;border-radius:12px;background:#131D31;border:1px solid rgba(148,163,184,0.18);'>"
        f"<div style='font-size:0.75rem;color:#94A3B8;margin-bottom:4px;'>AI Classification</div>"
        f"{render_risk_pill(prediction)}</div>",
        unsafe_allow_html=True,
    )

render_section_title("Patient Summary & Cardiac Biomarkers")
col_a, col_b = st.columns(2)
with col_a:
    st.markdown(
        f"""
        <div class="cp-card">
            <h4 style="margin-top:0;color:#5EEAD4;">Demographics & Vitals</h4>
            <p><b>Full Name:</b> {patient.get('full_name')}</p>
            <p><b>Age / Sex:</b> {patient.get('age')} yrs / {patient.get('gender')}</p>
            <p><b>Blood Group:</b> {patient.get('blood_group')}</p>
            <p><b>Contact:</b> {patient.get('mobile')} &middot; {patient.get('email') or 'N/A'}</p>
            <p><b>Anthropometrics:</b> {patient.get('height')} cm / {patient.get('weight')} kg (BMI {patient.get('bmi')})</p>
            <p><b>Baseline Vitals:</b> BP {patient.get('blood_pressure') or 'N/A'} &middot; HR {patient.get('heart_rate') or 'N/A'} bpm</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_b:
    st.markdown(
        f"""
        <div class="cp-card">
            <h4 style="margin-top:0;color:#5EEAD4;">Cardiac Stress & Lab Parameters</h4>
            <p><b>Chest Pain Type:</b> {patient.get('cp') or 'Pending'}</p>
            <p><b>Resting BP / Cholesterol:</b> {patient.get('trestbps') or 'N/A'} mmHg &middot; {patient.get('chol') or 'N/A'} mg/dl</p>
            <p><b>Fasting Sugar &gt; 120:</b> {patient.get('fbs') or 'N/A'} &middot; <b>Resting ECG:</b> {patient.get('restecg') or 'N/A'}</p>
            <p><b>Max Heart Rate / Ex. Angina:</b> {patient.get('thalach') or 'N/A'} bpm &middot; {patient.get('exang') or 'N/A'}</p>
            <p><b>Oldpeak / Slope:</b> {patient.get('oldpeak') if pd.notna(patient.get('oldpeak')) else 'N/A'} mm &middot; {patient.get('slope') or 'N/A'}</p>
            <p><b>Major Vessels / Thalassemia:</b> {patient.get('ca') if pd.notna(patient.get('ca')) else 'N/A'} &middot; {patient.get('thal') or 'N/A'}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Compute XAI & Tailored Recommendations if screened
xai_drivers = []
if patient.get("cp") is not None and pd.notna(patient.get("trestbps")):
    vec = encode_clinical_inputs(
        age=int(patient["age"]),
        sex_text=patient["gender"] if patient["gender"] in ("Male", "Female") else "Male",
        cp_text=patient["cp"],
        trestbps=int(patient["trestbps"]),
        chol=int(patient["chol"]),
        fbs_text=patient["fbs"],
        restecg_text=patient["restecg"],
        thalch=int(patient["thalach"]),
        exang_text=patient["exang"],
        oldpeak=float(patient["oldpeak"]),
        slope_text=patient["slope"],
        ca=int(patient["ca"]),
        thal_text=patient["thal"],
    )
    display_vals = {
        "age": f"{patient['age']} yrs",
        "sex": patient["gender"],
        "cp": patient["cp"],
        "trestbps": f"{patient['trestbps']} mmHg",
        "chol": f"{patient['chol']} mg/dl",
        "fbs": patient["fbs"],
        "restecg": patient["restecg"],
        "thalch": f"{patient['thalach']} bpm",
        "exang": patient["exang"],
        "oldpeak": f"{patient['oldpeak']} mm",
        "slope": patient["slope"],
        "ca": f"{patient['ca']} vessels",
        "thal": patient["thal"],
    }
    xai_drivers = compute_local_explanations(vec, display_vals)

recommendations = generate_tailored_recommendations(
    prediction=prediction,
    risk_prob=float(risk_prob) if pd.notna(risk_prob) else 0.0,
    patient=patient,
    clinical_params={
        "trestbps": patient.get("trestbps") or 120,
        "chol": patient.get("chol") or 200,
        "exang": patient.get("exang") or "No",
        "cp": patient.get("cp") or "Typical Angina",
        "fbs": patient.get("fbs") or "No",
    },
)

render_section_title("Explainable AI Drivers & Recommendations")
x_col, q_col = st.columns([2, 1])
with x_col:
    if xai_drivers:
        xai_df = pd.DataFrame(xai_drivers[:6])[
            ["label", "value", "impact_pct", "direction"]
        ]
        xai_df["impact_pct"] = xai_df["impact_pct"].apply(lambda x: f"{'+' if x > 0 else ''}{x:.1f}%")
        xai_df.columns = ["Clinical Feature", "Recorded Value", "Risk Impact", "Effect"]
        st.dataframe(xai_df, use_container_width=True, hide_index=True)
    else:
        st.info("This patient has not completed AI cardiac screening yet. Run screening to generate XAI drivers.")

    st.markdown("**Clinical Guidance:**")
    for rec in recommendations:
        st.markdown(f"- {rec}")

with q_col:
    qr_text = (
        f"HeartCare-AI | {report_no}\n"
        f"Patient: {patient['full_name']} ({patient['patient_id']})\n"
        f"Prediction: {prediction}\n"
        f"Developer: Ayush Anand"
    )
    qr_img = qrcode.make(qr_text)
    qr_buf = BytesIO()
    qr_img.save(qr_buf, format="PNG")
    st.image(qr_buf.getvalue(), caption=f"Verification QR ({report_no})", width=180)

render_section_title("Export Official PDF Report")
pdf_bytes = build_clinical_pdf(patient, recommendations, xai_drivers)
st.download_button(
    label=f"⬇ Download Clinical PDF Report ({report_no}.pdf)",
    data=pdf_bytes,
    file_name=f"{report_no}_Medical_Report.pdf",
    mime="application/pdf",
    type="primary",
    use_container_width=True,
)

render_footer()
