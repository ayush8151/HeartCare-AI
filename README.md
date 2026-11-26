# HeartCare-AI

**Clinical Cardiac Risk Intelligence, Explainable AI & Patient Management Platform**

> **Developer & Project Owner:** Ayush Anand

---

## Overview

**HeartCare-AI** is an end-to-end machine learning healthcare application designed for cardiovascular risk stratification, explainable clinical diagnostics, patient record management, and automated PDF reporting.

This redesigned platform features a modern dark clinical command-center architecture, multi-model cross-validation benchmarking, patient-level **Explainable AI (XAI)** counterfactual attribution, batch CSV triage, and in-memory clinical PDF report generation.

---

## Key Features

- **Executive Clinical Command Center**: Real-time cohort KPIs, interactive Plotly risk stratification donut, Age vs. Max Heart Rate scatter analytics, comorbidity prevalence charts, and a priority screening watchlist.
- **Structured Patient Intake**: 3-stage clinical registration with automated BMI calculation, split systolic/diastolic blood pressure capture, validation, and seamless transition to screening.
- **Cardiac Risk Screening & Local XAI**:
  - Screen any registered patient or experiment in **Quick Simulation Sandbox** mode.
  - Live AHA/ACC biomarker threshold flags (`Normal`, `Borderline`, `Elevated`) for Blood Pressure, Cholesterol, Max Heart Rate, ST Depression, and BMI.
  - Interactive Plotly risk probability gauge (`Low`, `Moderate`, `High` tiers).
  - **Per-Patient Explainable AI (XAI)** chart quantifying how each biomarker shifts predicted risk relative to the clinical cohort baseline.
  - **Batch CSV Screening** tab to triage multiple patient records at once and export predictions.
- **Patient Records & Clinical Inspector**: Multi-attribute search and filtering (ID, Name, City, Risk Status, Sex, Blood Group), full biomarker inspector, safe record deletion, and CSV export.
- **In-Memory Clinical PDF Reports**: Professional A4 PDF medical reports generated with ReportLab and embedded QR verification codes—streamed directly to download without cluttering workspace storage.
- **AI Model Lab**: Interactive evaluation dashboard comparing **Gradient Boosting**, **Random Forest**, **Extra Trees**, and **Logistic Regression** across 5-fold Stratified Cross-Validation, ROC-AUC curves, Confusion Matrix heatmaps, and Global Feature Importance.

---

## Machine Learning Pipeline

The reproducible training pipeline (`train_model.py`) processes the **UCI Heart Disease Multi-Cohort Dataset** (`heart_disease_uci.csv`, 920 records):

1. Cleans physiological zero entries and missing clinical measurements via median imputation.
2. Encodes 13 core cardiovascular predictors (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalch`, `exang`, `oldpeak`, `slope`, `ca`, `thal`).
3. Benchmarks 4 classifiers using 5-fold Stratified Cross-Validation and selects the top model by ROC-AUC.
4. Exports `heart_model.pkl` and `model_metrics.json` for live inference and model transparency.

---

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| Language | Python 3.11 |
| Web Framework | Streamlit (`st.navigation` multipage architecture) |
| Machine Learning | Scikit-learn, Joblib, Pandas, NumPy |
| Interactive Visualization | Plotly |
| Database | SQLite (`database.py`) |
| PDF & Verification | ReportLab, QRCode, Pillow |

---

## Project Structure

```text
HeartCare-AI/
├── app.py                     # Unified st.navigation entrypoint & session bootstrap
├── train_model.py             # Multi-model training, CV benchmarking & artifact export
├── database.py                # SQLite persistence layer & demo cohort seeding
├── heart_model.pkl            # Selected trained ML classifier
├── model_metrics.json         # Evaluation metrics, ROC curve, confusion matrix & baselines
├── heart_disease_uci.csv      # UCI Heart Disease dataset
├── requirements.txt           # Python dependencies
├── runtime.txt                # Python 3.11 runtime spec
├── .streamlit/
│   └── config.toml            # Dark clinical slate-teal theme configuration
├── utils/
│   ├── theme.py               # Shared CSS design system & UI components
│   ├── ml_engine.py           # Inference, local XAI attribution & clinical threshold checks
│   └── pdf_generator.py       # In-memory ReportLab PDF + QR code builder
└── views/
    ├── command_center.py      # Executive analytics dashboard
    ├── patient_intake.py      # 3-tab patient registration workflow
    ├── cardiac_screening.py   # Single patient screening, XAI & batch CSV triage
    ├── patient_records.py     # Searchable registry & clinical inspector
    ├── clinical_report.py     # Interactive report preview & PDF download
    └── ai_model_lab.py        # Benchmarks, ROC/CM diagnostics & developer info
```

---

## Running Locally

```bash
# 1. Create and activate Python 3.11 environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-train and benchmark ML models
python train_model.py

# 4. Launch HeartCare-AI
streamlit run app.py
```
live Application:
heartcare-ai.up.railway.app
---

## Ownership & Credits

- **Developer & Owner:** **Ayush Anand**
- *Disclaimer: HeartCare-AI is built for educational and clinical decision-support demonstration purposes only and is not a substitute for professional medical diagnosis.*
