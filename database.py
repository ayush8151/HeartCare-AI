"""
HeartCare-AI — SQLite Persistence Layer
Developer & Owner: Ayush Anand
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database.db"

PATIENT_COLUMNS = [
    "patient_id",
    "full_name",
    "gender",
    "dob",
    "age",
    "blood_group",
    "marital_status",
    "occupation",
    "mobile",
    "email",
    "address",
    "city",
    "state",
    "pincode",
    "guardian_name",
    "relationship",
    "emergency_mobile",
    "emergency_email",
    "height",
    "weight",
    "bmi",
    "blood_pressure",
    "heart_rate",
    "diabetes",
    "smoking",
    "alcohol",
    "family_history",
    "allergies",
    "medications",
    "past_history",
    "chief_complaint",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "prediction",
    "confidence",
    "registration_date",
    "registration_time",
    "risk_probability",
    "risk_tier",
    "assessed_at",
    "clinical_notes",
]


def get_connection() -> sqlite3.Connection:
    """Create a thread-safe SQLite connection to the clinical database."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize patients table and safely migrate new columns if upgrading an existing DB."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            full_name TEXT,
            gender TEXT,
            dob TEXT,
            age INTEGER,
            blood_group TEXT,
            marital_status TEXT,
            occupation TEXT,
            mobile TEXT,
            email TEXT,
            address TEXT,
            city TEXT,
            state TEXT,
            pincode TEXT,
            guardian_name TEXT,
            relationship TEXT,
            emergency_mobile TEXT,
            emergency_email TEXT,
            height REAL,
            weight REAL,
            bmi REAL,
            blood_pressure TEXT,
            heart_rate INTEGER,
            diabetes TEXT,
            smoking TEXT,
            alcohol TEXT,
            family_history TEXT,
            allergies TEXT,
            medications TEXT,
            past_history TEXT,
            chief_complaint TEXT,
            cp TEXT,
            trestbps INTEGER,
            chol INTEGER,
            fbs TEXT,
            restecg TEXT,
            thalach INTEGER,
            exang TEXT,
            oldpeak REAL,
            slope TEXT,
            ca INTEGER,
            thal TEXT,
            prediction TEXT,
            confidence REAL,
            registration_date TEXT,
            registration_time TEXT,
            risk_probability REAL,
            risk_tier TEXT,
            assessed_at TEXT,
            clinical_notes TEXT
        )
        """
    )

    existing_cols = {
        row[1] for row in cursor.execute("PRAGMA table_info(patients)").fetchall()
    }
    migrations = {
        "risk_probability": "REAL",
        "risk_tier": "TEXT",
        "assessed_at": "TEXT",
        "clinical_notes": "TEXT",
    }
    for col_name, col_type in migrations.items():
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE patients ADD COLUMN {col_name} {col_type}")

    conn.commit()
    conn.close()


def save_patient(data: Tuple[Any, ...]) -> None:
    """Insert a new patient record (supports 46-tuple legacy or 50-tuple extended format)."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    if len(data) == 46:
        data = data + (None, None, None, None)

    placeholders = ",".join(["?"] * len(PATIENT_COLUMNS))
    col_list = ",".join(PATIENT_COLUMNS)
    cursor.execute(
        f"INSERT INTO patients ({col_list}) VALUES ({placeholders})",
        data,
    )
    conn.commit()
    conn.close()


def get_patients_df() -> pd.DataFrame:
    """Return all patient records ordered newest first as a pandas DataFrame."""
    init_db()
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM patients ORDER BY rowid DESC", conn)
    conn.close()
    return df


def get_patients() -> List[Dict[str, Any]]:
    """Return all patients as a list of dictionaries."""
    init_db()
    conn = get_connection()
    rows = conn.execute("SELECT * FROM patients ORDER BY rowid DESC").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def latest_patient() -> Optional[Dict[str, Any]]:
    """Return the most recently registered patient as a dictionary."""
    init_db()
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM patients ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_patient_by_id(patient_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single patient record by ID."""
    init_db()
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def save_clinical_parameters(
    patient_id: str,
    cp: str,
    trestbps: int,
    chol: int,
    fbs: str,
    restecg: str,
    thalach: int,
    exang: str,
    oldpeak: float,
    slope: str,
    ca: int,
    thal: str,
) -> None:
    """Persist clinical cardiac test parameters for a patient."""
    init_db()
    conn = get_connection()
    conn.execute(
        """
        UPDATE patients
        SET
            cp = ?,
            trestbps = ?,
            chol = ?,
            fbs = ?,
            restecg = ?,
            thalach = ?,
            exang = ?,
            oldpeak = ?,
            slope = ?,
            ca = ?,
            thal = ?
        WHERE patient_id = ?
        """,
        (cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, patient_id),
    )
    conn.commit()
    conn.close()


def update_prediction(
    patient_id: str,
    prediction: str,
    confidence: float,
    risk_probability: Optional[float] = None,
    risk_tier: Optional[str] = None,
    clinical_notes: Optional[str] = None,
) -> None:
    """Store AI prediction output, probability, risk tier, and assessment timestamp."""
    init_db()
    conn = get_connection()
    assessed_at = datetime.now().strftime("%d-%m-%Y %I:%M %p")
    conn.execute(
        """
        UPDATE patients
        SET
            prediction = ?,
            confidence = ?,
            risk_probability = COALESCE(?, risk_probability),
            risk_tier = COALESCE(?, risk_tier),
            assessed_at = ?,
            clinical_notes = COALESCE(?, clinical_notes)
        WHERE patient_id = ?
        """,
        (
            prediction,
            confidence,
            risk_probability,
            risk_tier,
            assessed_at,
            clinical_notes,
            patient_id,
        ),
    )
    conn.commit()
    conn.close()


def delete_patient(patient_id: str) -> None:
    """Remove a patient record from the database."""
    init_db()
    conn = get_connection()
    conn.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))
    conn.commit()
    conn.close()


def seed_demo_patients(force: bool = False) -> int:
    """Populate realistic synthetic demo records when database is empty (or forced)."""
    init_db()
    conn = get_connection()
    existing_count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    conn.close()

    if existing_count > 0 and not force:
        return 0

    demo_records = [
        (
            "HC20261101091501", "Aarav Sharma", "Male", "1968-05-14", 58, "O+", "Married", "Senior Architect",
            "9811223344", "aarav.sharma@example.com", "42 Sector 18", "Noida", "Uttar Pradesh", "201301",
            "Meera Sharma", "Spouse", "9811223345", "meera.sharma@example.com",
            174.0, 84.0, 27.74, "152/94", 82, "Yes", "Yes", "Occasionally", "Yes",
            "None", "Atorvastatin 10mg", "Hypertension (5 yrs)", "Exertional chest tightness",
            "Asymptomatic", 152, 268, "Yes", "Left Ventricular Hypertrophy", 118, "Yes", 2.4, "Flat", 2, "Reversible Defect",
            "High Risk", 88.4, "18-11-2026", "09:15 AM", 88.4, "High", "18-11-2026 09:30 AM",
            "Elevated resting BP, hyperlipidemia, and exercise-induced ST depression."
        ),
        (
            "HC20261102103012", "Priya Nair", "Female", "1986-09-22", 40, "A+", "Married", "Software Lead",
            "9845011223", "priya.nair@example.com", "15 Indiranagar 2nd Stage", "Bengaluru", "Karnataka", "560038",
            "Karthik Nair", "Spouse", "9845011224", "",
            162.0, 58.0, 22.10, "116/76", 70, "No", "No", "No", "No",
            "Dust", "None", "None", "Annual preventive screening",
            "Atypical Angina", 116, 184, "No", "Normal", 172, "No", 0.2, "Upsloping", 0, "Normal",
            "Low Risk", 92.6, "19-11-2026", "10:30 AM", 7.4, "Low", "19-11-2026 10:42 AM",
            "Healthy lipid profile, strong chronotropic reserve."
        ),
        (
            "HC20261103141025", "Rohan Deshmukh", "Male", "1962-02-11", 64, "B+", "Married", "Retired Professor",
            "9820445566", "rohan.deshmukh@example.com", "88 Prabhat Road", "Pune", "Maharashtra", "411004",
            "Anjali Deshmukh", "Spouse", "9820445567", "",
            170.0, 79.0, 27.34, "146/90", 78, "Yes", "No", "No", "Yes",
            "Penicillin", "Metformin 500mg, Amlodipine 5mg", "Type 2 Diabetes", "Mild dyspnea on stairs",
            "Asymptomatic", 146, 254, "Yes", "ST-T Wave Abnormality", 124, "Yes", 1.9, "Flat", 1, "Fixed Defect",
            "High Risk", 83.1, "20-11-2026", "02:10 PM", 83.1, "High", "20-11-2026 02:25 PM",
            "Diabetic risk profile with ST-T abnormality and reduced max HR."
        ),
        (
            "HC20261104114500", "Sneha Kulkarni", "Female", "1977-11-03", 49, "AB+", "Married", "School Principal",
            "9765098765", "sneha.k@example.com", "21 Civil Lines", "Nagpur", "Maharashtra", "440001",
            "Vivek Kulkarni", "Spouse", "9765098766", "",
            159.0, 64.0, 25.32, "128/82", 74, "No", "No", "No", "Yes",
            "None", "None", "Borderline cholesterol", "Occasional palpitations",
            "Non-anginal Pain", 128, 226, "No", "Normal", 156, "No", 0.8, "Upsloping", 0, "Normal",
            "Low Risk", 78.5, "21-11-2026", "11:45 AM", 21.5, "Low", "21-11-2026 11:55 AM",
            "Mildly elevated lipids; lifestyle optimization advised."
        ),
        (
            "HC20261105162033", "Vikramaditya Singh", "Male", "1972-07-19", 54, "O-", "Married", "Operations Director",
            "9910033445", "vikram.singh@example.com", "104 Malviya Nagar", "Jaipur", "Rajasthan", "302017",
            "Kavita Singh", "Spouse", "9910033446", "",
            178.0, 91.0, 28.72, "142/92", 86, "No", "Yes", "Regularly", "Yes",
            "Sulfa drugs", "Telmisartan 40mg", "Smoking history 15 yrs", "Intermittent chest discomfort",
            "Asymptomatic", 142, 279, "No", "Left Ventricular Hypertrophy", 131, "Yes", 1.6, "Downsloping", 2, "Reversible Defect",
            "High Risk", 91.2, "22-11-2026", "04:20 PM", 91.2, "High", "22-11-2026 04:32 PM",
            "Multiple major vessels involved with reversible perfusion defect."
        ),
        (
            "HC20261106095510", "Ananya Chatterjee", "Female", "1993-03-28", 33, "B-", "Single", "Data Analyst",
            "9830112299", "ananya.c@example.com", "74 Salt Lake Sector V", "Kolkata", "West Bengal", "700091",
            "Subhash Chatterjee", "Father", "9830112200", "",
            165.0, 56.0, 20.57, "112/72", 68, "No", "No", "No", "No",
            "None", "None", "None", "Routine fitness clearance",
            "Typical Angina", 112, 172, "No", "Normal", 182, "No", 0.0, "Upsloping", 0, "Normal",
            "Low Risk", 95.4, "23-11-2026", "09:55 AM", 4.6, "Low", "23-11-2026 10:05 AM",
            "Optimal cardiovascular metrics across all parameters."
        ),
        (
            "HC20261107151244", "Kabir Malhotra", "Male", "1981-12-08", 44, "A-", "Married", "Entrepreneur",
            "9871122334", "kabir.m@example.com", "19 Model Town", "Ludhiana", "Punjab", "141002",
            "Neha Malhotra", "Spouse", "9871122335", "",
            176.0, 82.0, 26.47, "134/86", 79, "No", "No", "Occasionally", "Yes",
            "None", "None", "Stress-related fatigue", "Follow-up lipid & ECG workup",
            None, None, None, None, None, None, None, None, None, None, None,
            None, None, "24-11-2026", "03:12 PM", None, "Pending", None,
            "Awaiting clinical stress test & lipid panel entry."
        ),
    ]

    inserted = 0
    for record in demo_records:
        if get_patient_by_id(record[0]) is None:
            save_patient(record)
            inserted += 1
    return inserted


init_db()
