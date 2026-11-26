"""
HeartCare-AI — Multi-Model Training & Evaluation Pipeline
Developer & Owner: Ayush Anand
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart_disease_uci.csv"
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
    "age": "Age (years)",
    "sex": "Biological Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Serum Cholesterol",
    "fbs": "Fasting Blood Sugar > 120",
    "restecg": "Resting ECG",
    "thalch": "Max Heart Rate Achieved",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "ST Segment Slope",
    "ca": "Major Vessels (Fluoroscopy)",
    "thal": "Thalassemia Defect",
}


def load_and_preprocess(csv_path: Path = DATA_PATH):
    """Load the UCI Heart Disease dataset and encode clinical features cleanly."""
    df = pd.read_csv(csv_path)

    # Replace zero physiological readings in cholesterol and resting BP with NaN for imputation
    for col in ["trestbps", "chol"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= 0, col] = np.nan

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["thalch"] = pd.to_numeric(df["thalch"], errors="coerce")
    df["oldpeak"] = pd.to_numeric(df["oldpeak"], errors="coerce")
    df["ca"] = pd.to_numeric(df["ca"], errors="coerce")

    df["sex"] = df["sex"].map({"Male": 1, "Female": 0})
    df["cp"] = df["cp"].map(
        {
            "typical angina": 0,
            "atypical angina": 1,
            "non-anginal": 2,
            "asymptomatic": 3,
        }
    )

    def _bool_map(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        if s in ("true", "1", "yes"):
            return 1.0
        if s in ("false", "0", "no"):
            return 0.0
        return np.nan

    df["fbs"] = df["fbs"].apply(_bool_map)
    df["exang"] = df["exang"].apply(_bool_map)

    df["restecg"] = df["restecg"].map(
        {
            "normal": 0,
            "st-t abnormality": 1,
            "lv hypertrophy": 2,
        }
    )
    df["slope"] = df["slope"].map(
        {
            "upsloping": 0,
            "flat": 1,
            "downsloping": 2,
        }
    )
    df["thal"] = df["thal"].map(
        {
            "normal": 1,
            "fixed defect": 2,
            "reversable defect": 3,
        }
    )

    # Binary target: 0 = No significant disease, 1 = Coronary disease present (num > 0)
    y = (pd.to_numeric(df["num"], errors="coerce") > 0).astype(int)
    X = df[FEATURE_NAMES].copy()

    # Impute missing clinical values using median (mode-compatible for encoded ordinals)
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=FEATURE_NAMES)

    return X_imputed, y, df


def train_and_evaluate():
    """Benchmark multiple classifiers, select best by ROC-AUC, and export artifacts."""
    X, y, raw_df = load_and_preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=42,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    benchmark_results = []
    trained_models = {}

    for name, estimator in candidates.items():
        cv_auc = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_acc = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="accuracy")

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        y_prob = estimator.predict_proba(X_test)[:, 1]

        benchmark_results.append(
            {
                "model": name,
                "cv_roc_auc": round(float(cv_auc.mean()) * 100, 2),
                "cv_accuracy": round(float(cv_acc.mean()) * 100, 2),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
                "test_precision": round(float(precision_score(y_test, y_pred)) * 100, 2),
                "test_recall": round(float(recall_score(y_test, y_pred)) * 100, 2),
                "test_f1": round(float(f1_score(y_test, y_pred)) * 100, 2),
                "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)) * 100, 2),
            }
        )
        trained_models[name] = estimator

    # Select best model prioritizing test ROC-AUC and CV ROC-AUC
    benchmark_results.sort(
        key=lambda r: (r["test_roc_auc"], r["cv_roc_auc"]), reverse=True
    )
    best_name = benchmark_results[0]["model"]
    best_model = trained_models[best_name]

    y_best_pred = best_model.predict(X_test)
    y_best_prob = best_model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_best_prob)
    cm = confusion_matrix(y_test, y_best_pred).tolist()

    # Global feature importances
    if hasattr(best_model, "feature_importances_"):
        raw_imp = best_model.feature_importances_
    elif hasattr(best_model, "named_steps"):
        raw_imp = np.abs(best_model.named_steps["clf"].coef_[0])
        raw_imp = raw_imp / raw_imp.sum()
    else:
        raw_imp = np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)

    feature_importance = sorted(
        [
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "importance": round(float(imp) * 100, 2),
            }
            for feat, imp in zip(FEATURE_NAMES, raw_imp)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    # Compute baseline medians/means for local explainability reference
    baseline_stats = {
        feat: {
            "median": round(float(X_train[feat].median()), 3),
            "mean": round(float(X_train[feat].mean()), 3),
            "min": round(float(X_train[feat].min()), 3),
            "max": round(float(X_train[feat].max()), 3),
        }
        for feat in FEATURE_NAMES
    }

    # Save best model directly for seamless joblib.load() compatibility
    joblib.dump(best_model, MODEL_PATH)

    metrics_payload = {
        "project": "HeartCare-AI",
        "developer": "Ayush Anand",
        "selected_model": best_name,
        "dataset": {
            "name": "UCI Heart Disease Multi-Cohort Dataset",
            "total_records": int(len(X)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "positive_rate": round(float(y.mean()) * 100, 2),
            "cohorts": raw_df["dataset"].value_counts().to_dict()
            if "dataset" in raw_df.columns
            else {},
        },
        "benchmarks": benchmark_results,
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
        },
        "feature_importance": feature_importance,
        "baseline_stats": baseline_stats,
        "baseline_risk_prob": round(
            float(best_model.predict_proba(pd.DataFrame([X_train.median()], columns=FEATURE_NAMES))[0][1]) * 100,
            2,
        ),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Selected Best Model: {best_name}")
    print(json.dumps(benchmark_results, indent=2))
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
