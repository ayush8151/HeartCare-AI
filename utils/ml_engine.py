"""
HeartCare-AI — ML Inference, Local Explainability (XAI) & Clinical Decision Engine
Developer & Owner: Ayush Anand
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "heart_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

FEATURE_LABELS = {
    "age": "Age",
    "sex": "Biological Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting BP (mmHg)",
    "chol": "Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalch": "Max Heart Rate",
    "exang": "Exercise Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "ST Segment Slope",
    "ca": "Major Vessels (CA)",
    "thal": "Thalassemia",
}

CP_MAP = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3,
}

RESTECG_MAP = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2,
}

SLOPE_MAP = {
    "Upsloping": 0,
    "Flat": 1,
    "Downsloping": 2,
}

THAL_MAP = {
    "Normal": 1,
    "Fixed Defect": 2,
    "Reversible Defect": 3,
}


def load_model():
    """Load trained classifier from disk."""
    return joblib.load(MODEL_PATH)


def load_metrics() -> Dict[str, Any]:
    """Load precomputed model benchmarks, ROC curve, and baseline stats."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def encode_clinical_inputs(
    age: int,
    sex_text: str,
    cp_text: str,
    trestbps: int,
    chol: int,
    fbs_text: str,
    restecg_text: str,
    thalch: int,
    exang_text: str,
    oldpeak: float,
    slope_text: str,
    ca: int,
    thal_text: str,
) -> pd.DataFrame:
    """Convert human-readable clinical parameters into model feature vector."""
    row = {
        "age": int(age),
        "sex": 1 if sex_text == "Male" else 0,
        "cp": CP_MAP.get(cp_text, 0),
        "trestbps": int(trestbps),
        "chol": int(chol),
        "fbs": 1 if fbs_text == "Yes" else 0,
        "restecg": RESTECG_MAP.get(restecg_text, 0),
        "thalch": int(thalch),
        "exang": 1 if exang_text == "Yes" else 0,
        "oldpeak": float(oldpeak),
        "slope": SLOPE_MAP.get(slope_text, 1),
        "ca": int(ca),
        "thal": THAL_MAP.get(thal_text, 1),
    }
    return pd.DataFrame([row], columns=FEATURE_NAMES)


def predict_cardiac_risk(input_df: pd.DataFrame) -> Dict[str, Any]:
    """Run ML inference and return risk classification, probability, and tier."""
    model = load_model()
    pred_class = int(model.predict(input_df)[0])
    probs = model.predict_proba(input_df)[0]
    risk_prob = round(float(probs[1]) * 100, 2)
    confidence = round(float(max(probs)) * 100, 2)

    label = "High Risk" if pred_class == 1 else "Low Risk"
    if risk_prob >= 65:
        tier = "High"
    elif risk_prob >= 35:
        tier = "Moderate"
    else:
        tier = "Low"

    return {
        "prediction": label,
        "pred_class": pred_class,
        "risk_probability": risk_prob,
        "confidence": confidence,
        "risk_tier": tier,
    }


def compute_local_explanations(
    input_df: pd.DataFrame, display_values: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Compute patient-specific feature contributions using leave-one-out baseline substitution.
    Positive impact_pct means the patient's value pushes cardiac risk UP relative to cohort median.
    """
    model = load_model()
    metrics = load_metrics()
    baseline_stats = metrics.get("baseline_stats", {})

    patient_prob = float(model.predict_proba(input_df)[0][1]) * 100.0
    contributions = []

    for feat in FEATURE_NAMES:
        median_val = baseline_stats.get(feat, {}).get(
            "median", float(input_df[feat].iloc[0])
        )
        counterfactual = input_df.copy()
        counterfactual[feat] = median_val
        cf_prob = float(model.predict_proba(counterfactual)[0][1]) * 100.0
        impact = round(patient_prob - cf_prob, 2)

        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": str(display_values.get(feat, input_df[feat].iloc[0])),
                "impact_pct": impact,
                "abs_impact": abs(impact),
                "direction": "Increases Risk" if impact > 0 else ("Reduces Risk" if impact < 0 else "Neutral"),
            }
        )

    contributions.sort(key=lambda item: item["abs_impact"], reverse=True)
    return contributions


def evaluate_clinical_thresholds(
    trestbps: float,
    chol: float,
    thalach: float,
    oldpeak: float,
    bmi: float = None,
    age: int = 50,
) -> List[Dict[str, str]]:
    """Evaluate clinical biomarkers against standard cardiology reference ranges."""
    checks = []

    # Resting Blood Pressure
    if trestbps >= 140:
        checks.append({"metric": "Resting BP", "value": f"{int(trestbps)} mmHg", "status": "Elevated", "note": "Stage 2 Hypertension threshold (>=140)"})
    elif trestbps >= 120:
        checks.append({"metric": "Resting BP", "value": f"{int(trestbps)} mmHg", "status": "Borderline", "note": "Elevated / Stage 1 range (120-139)"})
    else:
        checks.append({"metric": "Resting BP", "value": f"{int(trestbps)} mmHg", "status": "Normal", "note": "Optimal (<120 mmHg)"})

    # Serum Cholesterol
    if chol >= 240:
        checks.append({"metric": "Cholesterol", "value": f"{int(chol)} mg/dl", "status": "Elevated", "note": "High total cholesterol (>=240)"})
    elif chol >= 200:
        checks.append({"metric": "Cholesterol", "value": f"{int(chol)} mg/dl", "status": "Borderline", "note": "Borderline high (200-239)"})
    else:
        checks.append({"metric": "Cholesterol", "value": f"{int(chol)} mg/dl", "status": "Normal", "note": "Desirable (<200 mg/dl)"})

    # Max Heart Rate relative to age-predicted max (220 - age)
    predicted_max = max(120, 220 - int(age))
    hr_ratio = thalach / predicted_max
    if hr_ratio < 0.65:
        checks.append({"metric": "Max Heart Rate", "value": f"{int(thalach)} bpm", "status": "Borderline", "note": f"Below 65% of age-predicted max ({predicted_max})"})
    else:
        checks.append({"metric": "Max Heart Rate", "value": f"{int(thalach)} bpm", "status": "Normal", "note": f"Adequate chronotropic response (target ~{predicted_max})"})

    # ST Depression (Oldpeak)
    if oldpeak >= 2.0:
        checks.append({"metric": "ST Depression", "value": f"{oldpeak:.1f} mm", "status": "Elevated", "note": "Significant exercise ST depression (>=2.0)"})
    elif oldpeak >= 1.0:
        checks.append({"metric": "ST Depression", "value": f"{oldpeak:.1f} mm", "status": "Borderline", "note": "Mild ST depression (1.0-1.9)"})
    else:
        checks.append({"metric": "ST Depression", "value": f"{oldpeak:.1f} mm", "status": "Normal", "note": "Minimal / normal ST segment (<1.0)"})

    if bmi is not None and pd.notna(bmi):
        if bmi >= 30:
            checks.append({"metric": "BMI", "value": f"{bmi:.1f}", "status": "Elevated", "note": "Obesity range (>=30.0)"})
        elif bmi >= 25:
            checks.append({"metric": "BMI", "value": f"{bmi:.1f}", "status": "Borderline", "note": "Overweight range (25.0-29.9)"})
        else:
            checks.append({"metric": "BMI", "value": f"{bmi:.1f}", "status": "Normal", "note": "Healthy weight range (<25.0)"})

    return checks


def generate_tailored_recommendations(
    prediction: str,
    risk_prob: float,
    patient: Dict[str, Any],
    clinical_params: Dict[str, Any],
) -> List[str]:
    """Generate personalized clinical & lifestyle guidance based on patient data."""
    recs: List[str] = []

    if prediction == "High Risk" or risk_prob >= 50:
        recs.append("Schedule an expedited consultation with a board-certified cardiologist for diagnostic workup (ECG, Echocardiogram, or Stress Angiography).")
    else:
        recs.append("Maintain annual preventive cardiovascular screening and continue monitoring key vitals.")

    if clinical_params.get("trestbps", 0) >= 130:
        recs.append("Adopt a low-sodium DASH diet (<1,500–2,000 mg sodium/day) and log home blood pressure readings twice daily.")

    if clinical_params.get("chol", 0) >= 200:
        recs.append("Reduce saturated/trans fats, increase soluble fiber intake, and discuss a fasting lipid panel with your physician.")

    if clinical_params.get("exang") == "Yes" or clinical_params.get("cp") == "Asymptomatic":
        recs.append("Avoid unmonitored high-intensity exertion until ischemia risk is cleared by a cardiologist.")
    else:
        recs.append("Aim for at least 150 minutes of moderate aerobic activity per week (e.g., brisk walking, cycling).")

    if patient.get("smoking") == "Yes":
        recs.append("Initiate structured smoking cessation support immediately; tobacco use sharply accelerates coronary plaque progression.")

    if patient.get("diabetes") == "Yes" or clinical_params.get("fbs") == "Yes":
        recs.append("Optimize glycemic control (HbA1c monitoring) alongside blood pressure and lipid management.")

    if patient.get("family_history") == "Yes":
        recs.append("Due to positive family cardiac history, maintain proactive 6-month preventive biomarker follow-ups.")

    return recs
