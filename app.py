"""
HeartCare-AI — Main Application Entrypoint
Developer & Owner: Ayush Anand
"""

import streamlit as st

from database import init_db, seed_demo_patients
from utils.theme import apply_theme, render_sidebar_brand

st.set_page_config(
    page_title="HeartCare-AI | Ayush Anand",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
init_db()

if "demo_seeded_checked" not in st.session_state:
    seed_demo_patients(force=False)
    st.session_state["demo_seeded_checked"] = True

render_sidebar_brand()

pages = {
    "Clinical Operations": [
        st.Page("views/command_center.py", title="Command Center", icon="📊", default=True),
        st.Page("views/patient_intake.py", title="Patient Intake", icon="📝"),
        st.Page("views/cardiac_screening.py", title="Cardiac Screening & XAI", icon="🫀"),
    ],
    "Records & Reporting": [
        st.Page("views/patient_records.py", title="Patient Records", icon="🗂️"),
        st.Page("views/clinical_report.py", title="Clinical PDF Report", icon="📄"),
    ],
    "Intelligence & System": [
        st.Page("views/ai_model_lab.py", title="AI Model Lab & About", icon="🧠"),
    ],
}

pg = st.navigation(pages)
pg.run()
