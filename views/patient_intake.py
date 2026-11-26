"""
HeartCare-AI — Structured Patient Intake & Registration
Developer & Owner: Ayush Anand
"""

from datetime import date, datetime

import streamlit as st

from database import save_patient
from utils.theme import render_footer, render_hero, render_section_title

render_hero(
    badge="PATIENT INTAKE WORKFLOW",
    title="Patient Registration",
    subtitle="Capture demographics, vitals, lifestyle risk factors, and clinical history prior to AI cardiac screening",
)

patient_id = "HC" + datetime.now().strftime("%Y%m%d%H%M%S")

tab_demo, tab_vitals, tab_history = st.tabs(
    ["1. Demographics & Contact", "2. Vitals & Risk Factors", "3. Clinical History & Submit"]
)

with tab_demo:
    render_section_title("Personal & Emergency Information")
    c1, c2 = st.columns(2)
    with c1:
        st.text_input("Patient ID (Auto-Generated)", value=patient_id, disabled=True)
        full_name = st.text_input("Full Name *", placeholder="e.g., Arjun Verma")
        gender = st.selectbox("Biological Sex *", ["Male", "Female", "Other"])
        blood_group = st.selectbox("Blood Group", ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"])
        mobile = st.text_input("Mobile Number (10 digits) *", placeholder="9876543210")
        email = st.text_input("Email Address", placeholder="patient@example.com")

    with c2:
        dob = st.date_input(
            "Date of Birth",
            value=date(1980, 1, 1),
            min_value=date(1900, 1, 1),
            max_value=date.today(),
        )
        today = date.today()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        st.number_input("Calculated Age (yrs)", value=age, disabled=True)
        marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Widowed"])
        occupation = st.text_input("Occupation", placeholder="e.g., Engineer, Teacher")
        city = st.text_input("City", placeholder="e.g., New Delhi")
        state = st.selectbox(
            "State",
            [
                "Delhi", "Maharashtra", "Karnataka", "Uttar Pradesh", "Tamil Nadu",
                "Telangana", "West Bengal", "Gujarat", "Rajasthan", "Kerala",
                "Punjab", "Haryana", "Madhya Pradesh", "Bihar", "Odisha", "Other",
            ],
        )

    c3, c4 = st.columns(2)
    with c3:
        address = st.text_input("Street Address")
        pincode = st.text_input("PIN Code", placeholder="110001")
    with c4:
        guardian_name = st.text_input("Emergency Contact / Guardian Name *", placeholder="e.g., Sunita Verma")
        e_col1, e_col2 = st.columns(2)
        with e_col1:
            relationship = st.selectbox(
                "Relationship",
                ["Spouse", "Father", "Mother", "Son", "Daughter", "Brother", "Sister", "Friend", "Other"],
            )
        with e_col2:
            emergency_mobile = st.text_input("Emergency Phone (10 digits) *", placeholder="9876543211")
        emergency_email = st.text_input("Emergency Email (Optional)")

with tab_vitals:
    render_section_title("Baseline Anthropometrics & Lifestyle")
    v1, v2 = st.columns(2)
    with v1:
        height = st.number_input("Height (cm)", min_value=80.0, max_value=240.0, value=170.0, step=0.5)
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=220.0, value=72.0, step=0.5)
        bmi = round(weight / ((height / 100.0) ** 2), 2)
        bmi_status = "Normal" if bmi < 25 else ("Overweight" if bmi < 30 else "Obese")
        st.metric("Calculated BMI", f"{bmi}", delta=bmi_status)

        bp_col1, bp_col2 = st.columns(2)
        with bp_col1:
            sys_bp = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=250, value=122)
        with bp_col2:
            dia_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=150, value=80)
        blood_pressure = f"{int(sys_bp)}/{int(dia_bp)}"
        heart_rate = st.number_input("Resting Heart Rate (BPM)", min_value=35, max_value=220, value=74)

    with v2:
        diabetes = st.selectbox("Diabetes Mellitus", ["No", "Yes"])
        smoking = st.selectbox("Smoking History", ["No", "Yes"])
        alcohol = st.selectbox("Alcohol Consumption", ["No", "Occasionally", "Regularly"])
        family_history = st.selectbox("Family History of Heart Disease", ["No", "Yes"])

with tab_history:
    render_section_title("Medical Background & Intake Confirmation")
    h1, h2 = st.columns(2)
    with h1:
        allergies = st.text_area("Known Allergies", placeholder="Penicillin, Sulfa, None...")
        medications = st.text_area("Current Medications", placeholder="Metformin, Statins, None...")
    with h2:
        past_history = st.text_area("Past Medical / Surgical History", placeholder="Hypertension, Prior ECG...")
        chief_complaint = st.text_area("Chief Complaint / Reason for Visit", placeholder="Chest discomfort, preventive screening...")

    consent = st.checkbox("I verify that the clinical intake information above is accurate.")

    b1, b2 = st.columns(2)
    with b1:
        save_only = st.button("💾 Save Patient Record", use_container_width=True)
    with b2:
        save_and_screen = st.button("🫀 Save & Launch Cardiac Screening", type="primary", use_container_width=True)

    if save_only or save_and_screen:
        errors = []
        if not full_name.strip():
            errors.append("Full Name is required.")
        if not mobile.strip().isdigit() or len(mobile.strip()) != 10:
            errors.append("Mobile Number must be exactly 10 digits.")
        if not guardian_name.strip():
            errors.append("Emergency Contact / Guardian Name is required.")
        if not emergency_mobile.strip().isdigit() or len(emergency_mobile.strip()) != 10:
            errors.append("Emergency Phone must be exactly 10 digits.")
        if not consent:
            errors.append("Please check the verification declaration before saving.")

        if errors:
            for err in errors:
                st.error(err)
        else:
            now = datetime.now()
            record = (
                patient_id,
                full_name.strip(),
                gender,
                str(dob),
                int(age),
                blood_group,
                marital_status,
                occupation.strip(),
                mobile.strip(),
                email.strip(),
                address.strip(),
                city.strip(),
                state,
                pincode.strip(),
                guardian_name.strip(),
                relationship,
                emergency_mobile.strip(),
                emergency_email.strip(),
                float(height),
                float(weight),
                float(bmi),
                blood_pressure,
                int(heart_rate),
                diabetes,
                smoking,
                alcohol,
                family_history,
                allergies.strip() or "None",
                medications.strip() or "None",
                past_history.strip() or "None",
                chief_complaint.strip() or "Preventive Cardiac Screening",
                None, None, None, None, None, None, None, None, None, None, None,
                None, None,
                now.strftime("%d-%m-%Y"),
                now.strftime("%I:%M %p"),
                None, "Pending", None, None,
            )
            save_patient(record)
            st.session_state["selected_patient_id"] = patient_id
            st.success(f"Patient **{full_name.strip()}** (`{patient_id}`) registered successfully.")
            if save_and_screen:
                st.switch_page("views/cardiac_screening.py")

render_footer()
