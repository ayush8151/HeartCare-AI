"""
HeartCare-AI — AI Cardiac Risk Screening, Local XAI & Batch Triage
Developer & Owner: Ayush Anand
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database import (
    get_patient_by_id,
    get_patients,
    save_clinical_parameters,
    update_prediction,
)
from utils.ml_engine import (
    compute_local_explanations,
    encode_clinical_inputs,
    evaluate_clinical_thresholds,
    generate_tailored_recommendations,
    predict_cardiac_risk,
)
from utils.theme import render_footer, render_hero, render_risk_pill, render_section_title

render_hero(
    badge="AI DIAGNOSTIC WORKBENCH",
    title="Cardiac Risk Screening & Explainable AI",
    subtitle="Run multi-parameter coronary risk prediction with per-patient feature attribution and batch CSV triage",
)

tab_single, tab_batch = st.tabs(["Single Patient Assessment & XAI", "Batch CSV Screening"])

with tab_single:
    patients = get_patients()
    mode = st.radio(
        "Assessment Mode",
        ["Registered Patient Record", "Quick Simulation Sandbox (No DB Save)"],
        horizontal=True,
    )

    selected_patient = None
    if mode == "Registered Patient Record":
        if not patients:
            st.warning("No registered patients found. Register a patient first or switch to Simulation Sandbox.")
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
            "Select Patient to Screen",
            options=id_list,
            index=id_list.index(default_id),
            format_func=lambda pid: labels_map[pid],
        )
        st.session_state["selected_patient_id"] = chosen_id
        selected_patient = get_patient_by_id(chosen_id)

        p1, p2, p3, p4 = st.columns(4)
        p1.info(f"**Patient:** {selected_patient['full_name']}")
        p2.info(f"**Age / Sex:** {selected_patient['age']} yrs / {selected_patient['gender']}")
        p3.info(f"**Baseline BP / HR:** {selected_patient.get('blood_pressure') or 'N/A'} | {selected_patient.get('heart_rate') or 'N/A'} bpm")
        p4.markdown(
            f"<div style='padding:0.55rem 0.75rem;border-radius:10px;background:#131D31;border:1px solid rgba(148,163,184,0.2);'>"
            f"<div style='font-size:0.75rem;color:#94A3B8;'>Current Status</div>"
            f"{render_risk_pill(selected_patient.get('prediction'))}</div>",
            unsafe_allow_html=True,
        )

    render_section_title("Clinical Biomarkers & Stress Test Parameters")

    # Pre-fill defaults from existing patient record if available
    def_age = int(selected_patient["age"]) if selected_patient and selected_patient.get("age") else 52
    def_sex = selected_patient["gender"] if selected_patient and selected_patient.get("gender") in ("Male", "Female") else "Male"
    def_bp = int(selected_patient["trestbps"]) if selected_patient and pd.notna(selected_patient.get("trestbps")) else 128
    if selected_patient and pd.isna(selected_patient.get("trestbps")) and selected_patient.get("blood_pressure"):
        try:
            def_bp = int(str(selected_patient["blood_pressure"]).split("/")[0])
        except ValueError:
            pass
    def_chol = int(selected_patient["chol"]) if selected_patient and pd.notna(selected_patient.get("chol")) else 215
    def_thalach = int(selected_patient["thalach"]) if selected_patient and pd.notna(selected_patient.get("thalach")) else 148
    def_oldpeak = float(selected_patient["oldpeak"]) if selected_patient and pd.notna(selected_patient.get("oldpeak")) else 1.0

    cp_opts = ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
    restecg_opts = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"]
    slope_opts = ["Upsloping", "Flat", "Downsloping"]
    thal_opts = ["Normal", "Fixed Defect", "Reversible Defect"]

    def _idx(opts, val, fallback=0):
        return opts.index(val) if val in opts else fallback

    col_l, col_r = st.columns(2)
    with col_l:
        age_in = st.number_input("Age (years)", min_value=18, max_value=110, value=def_age)
        sex_in = st.selectbox("Biological Sex", ["Male", "Female"], index=0 if def_sex == "Male" else 1)
        cp_in = st.selectbox(
            "Chest Pain Classification",
            cp_opts,
            index=_idx(cp_opts, selected_patient.get("cp") if selected_patient else None, 1),
        )
        trestbps_in = st.number_input("Resting Systolic BP (mmHg)", min_value=75, max_value=240, value=def_bp)
        chol_in = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=def_chol)
        fbs_in = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            ["No", "Yes"],
            index=1 if selected_patient and selected_patient.get("fbs") == "Yes" else 0,
        )

    with col_r:
        restecg_in = st.selectbox(
            "Resting ECG Findings",
            restecg_opts,
            index=_idx(restecg_opts, selected_patient.get("restecg") if selected_patient else None, 0),
        )
        thalach_in = st.number_input("Maximum Heart Rate Achieved (bpm)", min_value=60, max_value=230, value=def_thalach)
        exang_in = st.selectbox(
            "Exercise-Induced Angina",
            ["No", "Yes"],
            index=1 if selected_patient and selected_patient.get("exang") == "Yes" else 0,
        )
        oldpeak_in = st.number_input("ST Depression (Oldpeak, mm)", min_value=0.0, max_value=8.0, value=def_oldpeak, step=0.1)
        slope_in = st.selectbox(
            "Peak Exercise ST Segment Slope",
            slope_opts,
            index=_idx(slope_opts, selected_patient.get("slope") if selected_patient else None, 1),
        )
        c_sub1, c_sub2 = st.columns(2)
        with c_sub1:
            ca_val = int(selected_patient["ca"]) if selected_patient and pd.notna(selected_patient.get("ca")) else 0
            ca_in = st.selectbox("Major Vessels (Fluoroscopy 0-3)", [0, 1, 2, 3], index=min(max(ca_val, 0), 3))
        with c_sub2:
            thal_in = st.selectbox(
                "Thalassemia Stress Defect",
                thal_opts,
                index=_idx(thal_opts, selected_patient.get("thal") if selected_patient else None, 0),
            )

    # Live Clinical Biomarker Threshold Preview
    checks = evaluate_clinical_thresholds(
        trestbps=trestbps_in,
        chol=chol_in,
        thalach=thalach_in,
        oldpeak=oldpeak_in,
        bmi=selected_patient.get("bmi") if selected_patient else None,
        age=age_in,
    )
    chk_cols = st.columns(len(checks))
    for col, chk in zip(chk_cols, checks):
        border_col = (
            "#F43F5E" if chk["status"] == "Elevated"
            else ("#F59E0B" if chk["status"] == "Borderline" else "#10B981")
        )
        col.markdown(
            f"""
            <div style="background:#131D31;border:1px solid rgba(148,163,184,0.16);border-left:4px solid {border_col};border-radius:10px;padding:0.65rem 0.75rem;">
                <div style="font-size:0.72rem;color:#94A3B8;text-transform:uppercase;">{chk['metric']}</div>
                <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;">{chk['value']}</div>
                <div style="font-size:0.74rem;color:{border_col};font-weight:600;">{chk['status']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    run_btn = st.button("🫀 Analyze Cardiac Risk & Generate XAI Breakdown", type="primary", use_container_width=True)

    if run_btn:
        input_df = encode_clinical_inputs(
            age=age_in,
            sex_text=sex_in,
            cp_text=cp_in,
            trestbps=trestbps_in,
            chol=chol_in,
            fbs_text=fbs_in,
            restecg_text=restecg_in,
            thalch=thalach_in,
            exang_text=exang_in,
            oldpeak=oldpeak_in,
            slope_text=slope_in,
            ca=ca_in,
            thal_text=thal_in,
        )
        result = predict_cardiac_risk(input_df)
        display_vals = {
            "age": f"{age_in} yrs",
            "sex": sex_in,
            "cp": cp_in,
            "trestbps": f"{trestbps_in} mmHg",
            "chol": f"{chol_in} mg/dl",
            "fbs": fbs_in,
            "restecg": restecg_in,
            "thalch": f"{thalach_in} bpm",
            "exang": exang_in,
            "oldpeak": f"{oldpeak_in:.1f} mm",
            "slope": slope_in,
            "ca": f"{ca_in} vessels",
            "thal": thal_in,
        }
        xai_list = compute_local_explanations(input_df, display_vals)

        if selected_patient is not None:
            save_clinical_parameters(
                selected_patient["patient_id"],
                cp_in, trestbps_in, chol_in, fbs_in, restecg_in,
                thalach_in, exang_in, oldpeak_in, slope_in, ca_in, thal_in,
            )
            top_driver = xai_list[0]["label"] if xai_list else "Clinical profile"
            update_prediction(
                selected_patient["patient_id"],
                result["prediction"],
                result["confidence"],
                risk_probability=result["risk_probability"],
                risk_tier=result["risk_tier"],
                clinical_notes=f"Top model driver: {top_driver} | Risk prob: {result['risk_probability']}%",
            )
            st.toast("Screening saved to patient clinical record!", icon="✅")

        render_section_title("AI Risk Assessment Output")
        res_l, res_r = st.columns([1, 1.3])

        with res_l:
            gauge_color = "#F43F5E" if result["prediction"] == "High Risk" else "#10B981"
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["risk_probability"],
                    number={"suffix": "%", "font": {"size": 40, "color": "#F8FAFC"}},
                    title={"text": f"{result['prediction']} ({result['risk_tier']} Tier)", "font": {"size": 17, "color": gauge_color}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                        "bar": {"color": gauge_color},
                        "bgcolor": "#192640",
                        "steps": [
                            {"range": [0, 35], "color": "rgba(16, 185, 129, 0.22)"},
                            {"range": [35, 65], "color": "rgba(245, 158, 11, 0.22)"},
                            {"range": [65, 100], "color": "rgba(244, 63, 94, 0.22)"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                margin=dict(t=45, b=10, l=25, r=25),
                height=290,
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.metric("Model Decision Confidence", f"{result['confidence']:.2f}%")

        with res_r:
            st.markdown("##### Explainable AI (XAI) — Patient-Specific Feature Attribution")
            top_xai = xai_list[:8][::-1]
            bar_colors = ["#F43F5E" if d["impact_pct"] > 0 else "#10B981" for d in top_xai]
            fig_xai = go.Figure(
                go.Bar(
                    x=[d["impact_pct"] for d in top_xai],
                    y=[f"{d['label']} ({d['value']})" for d in top_xai],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{'+' if d['impact_pct'] > 0 else ''}{d['impact_pct']:.1f}%" for d in top_xai],
                    textposition="outside",
                )
            )
            fig_xai.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(19,29,49,0.5)",
                font=dict(color="#E2E8F0", size=11.5),
                margin=dict(t=10, b=20, l=10, r=45),
                height=340,
                xaxis=dict(title="Probability Shift vs. Cohort Baseline (%)", gridcolor="rgba(148,163,184,0.12)", zeroline=True, zerolinecolor="#94A3B8"),
                yaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
            )
            st.plotly_chart(fig_xai, use_container_width=True)

        # Personalized Recommendations
        render_section_title("Personalized Clinical Guidance")
        recs = generate_tailored_recommendations(
            prediction=result["prediction"],
            risk_prob=result["risk_probability"],
            patient=selected_patient or {"smoking": "No", "diabetes": "No", "family_history": "No"},
            clinical_params={
                "trestbps": trestbps_in,
                "chol": chol_in,
                "exang": exang_in,
                "cp": cp_in,
                "fbs": fbs_in,
            },
        )
        for rec in recs:
            st.markdown(f"- {rec}")

        if selected_patient is not None:
            st.markdown("")
            act1, act2 = st.columns(2)
            with act1:
                if st.button("📄 Open Clinical PDF Report", use_container_width=True):
                    st.switch_page("views/clinical_report.py")
            with act2:
                if st.button("🗂️ View in Patient Records", use_container_width=True):
                    st.switch_page("views/patient_records.py")

with tab_batch:
    render_section_title("Batch Patient Risk Triage (CSV Upload)")
    st.caption(
        "Upload a CSV containing clinical columns (`age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang, oldpeak, slope, ca, thal`) "
        "to screen multiple patients simultaneously."
    )

    sample_template = pd.DataFrame(
        [
            {
                "patient_name": "Sample High Risk",
                "age": 61, "sex": "Male", "cp": "Asymptomatic", "trestbps": 154, "chol": 274,
                "fbs": "Yes", "restecg": "Left Ventricular Hypertrophy", "thalch": 116,
                "exang": "Yes", "oldpeak": 2.3, "slope": "Flat", "ca": 2, "thal": "Reversible Defect",
            },
            {
                "patient_name": "Sample Low Risk",
                "age": 38, "sex": "Female", "cp": "Atypical Angina", "trestbps": 114, "chol": 182,
                "fbs": "No", "restecg": "Normal", "thalch": 176,
                "exang": "No", "oldpeak": 0.1, "slope": "Upsloping", "ca": 0, "thal": "Normal",
            },
        ]
    )

    dl_col, up_col = st.columns([1, 2])
    with dl_col:
        st.download_button(
            "⬇ Download CSV Template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="heartcare_batch_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with up_col:
        uploaded = st.file_uploader("Upload Clinical CSV", type=["csv"])

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        scored_rows = []
        for idx, row in batch_df.iterrows():
            vec = encode_clinical_inputs(
                age=int(row.get("age", 50)),
                sex_text=str(row.get("sex", "Male")),
                cp_text=str(row.get("cp", "Typical Angina")),
                trestbps=int(row.get("trestbps", 120)),
                chol=int(row.get("chol", 200)),
                fbs_text=str(row.get("fbs", "No")),
                restecg_text=str(row.get("restecg", "Normal")),
                thalch=int(row.get("thalch", 150)),
                exang_text=str(row.get("exang", "No")),
                oldpeak=float(row.get("oldpeak", 0.5)),
                slope_text=str(row.get("slope", "Upsloping")),
                ca=int(row.get("ca", 0)),
                thal_text=str(row.get("thal", "Normal")),
            )
            res = predict_cardiac_risk(vec)
            scored_rows.append(
                {
                    "Row": idx + 1,
                    "Patient": row.get("patient_name", f"Patient #{idx + 1}"),
                    "Age": row.get("age"),
                    "Sex": row.get("sex"),
                    "Prediction": res["prediction"],
                    "Risk Probability (%)": res["risk_probability"],
                    "Risk Tier": res["risk_tier"],
                    "Confidence (%)": res["confidence"],
                }
            )

        out_df = pd.DataFrame(scored_rows)
        b_high = int((out_df["Prediction"] == "High Risk").sum())
        b_low = int((out_df["Prediction"] == "Low Risk").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Screened Records", len(out_df))
        m2.metric("High Risk Flagged", b_high)
        m3.metric("Low Risk Cleared", b_low)

        st.dataframe(out_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download Scored Batch Results",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="heartcare_batch_predictions.csv",
            mime="text/csv",
        )

render_footer()
