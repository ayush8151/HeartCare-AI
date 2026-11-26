"""
HeartCare-AI — In-Memory Clinical PDF Report Generator
Developer & Owner: Ayush Anand
"""

from io import BytesIO
from typing import Any, Dict, List

import pandas as pd
import qrcode
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _safe(val: Any, suffix: str = "", default: str = "N/A") -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or str(val).strip() == "":
        return default
    return f"{val}{suffix}"


def build_clinical_pdf(
    patient: Dict[str, Any],
    recommendations: List[str],
    xai_drivers: List[Dict[str, Any]],
) -> bytes:
    """Render a clean, modern PDF medical assessment report entirely in memory."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )

    styles = getSampleStyleSheet()
    header_title = ParagraphStyle(
        "CPHeaderTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        textColor=colors.white,
        alignment=TA_LEFT,
        spaceAfter=2,
    )
    header_sub = ParagraphStyle(
        "CPHeaderSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#CCFBF1"),
        alignment=TA_LEFT,
    )
    section_hdr = ParagraphStyle(
        "CPSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "CPBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.3,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    small_muted = ParagraphStyle(
        "CPMuted",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#64748B"),
        alignment=TA_CENTER,
    )

    story = []

    # Branded Top Banner
    report_no = f"HC-{patient['patient_id']}"
    banner_table = Table(
        [
            [
                Paragraph("HEARTCARE-AI", header_title),
                Paragraph(
                    f"<b>Report ID:</b> {report_no}<br/>"
                    f"<b>Registered:</b> {_safe(patient.get('registration_date'))}<br/>"
                    f"<b>Assessed:</b> {_safe(patient.get('assessed_at'), default='Pending')}",
                    ParagraphStyle(
                        "BannerMeta",
                        parent=styles["Normal"],
                        fontSize=8.5,
                        textColor=colors.white,
                        alignment=TA_LEFT,
                    ),
                ),
            ],
            [
                Paragraph("Clinical Cardiac Risk Intelligence &amp; Decision Support Report", header_sub),
                "",
            ],
        ],
        colWidths=[118 * mm, 60 * mm],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("SPAN", (0, 1), (1, 1)),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("LINEBELOW", (0, 1), (1, 1), 2.5, colors.HexColor("#14B8A6")),
            ]
        )
    )
    story.append(banner_table)
    story.append(Spacer(1, 10))

    # Risk Summary Banner
    prediction = _safe(patient.get("prediction"), default="Pending")
    risk_prob = patient.get("risk_probability")
    confidence = patient.get("confidence")
    prob_str = f"{float(risk_prob):.1f}%" if pd.notna(risk_prob) else "N/A"
    conf_str = f"{float(confidence):.1f}%" if pd.notna(confidence) else "N/A"

    if prediction == "High Risk":
        badge_bg = colors.HexColor("#FFE4E6")
        badge_border = colors.HexColor("#E11D48")
        badge_fg = colors.HexColor("#9F1239")
    elif prediction == "Low Risk":
        badge_bg = colors.HexColor("#D1FAE5")
        badge_border = colors.HexColor("#059669")
        badge_fg = colors.HexColor("#065F46")
    else:
        badge_bg = colors.HexColor("#FEF3C7")
        badge_border = colors.HexColor("#D97706")
        badge_fg = colors.HexColor("#92400E")

    risk_box = Table(
        [
            [
                Paragraph(f"<b>AI RISK STATUS: {prediction.upper()}</b>", ParagraphStyle("RS", fontName="Helvetica-Bold", fontSize=11, textColor=badge_fg)),
                Paragraph(f"<b>Disease Probability:</b> {prob_str}", ParagraphStyle("RP", fontName="Helvetica-Bold", fontSize=10, textColor=badge_fg)),
                Paragraph(f"<b>Model Confidence:</b> {conf_str}", ParagraphStyle("RC", fontName="Helvetica-Bold", fontSize=10, textColor=badge_fg)),
            ]
        ],
        colWidths=[70 * mm, 54 * mm, 54 * mm],
    )
    risk_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), badge_bg),
                ("BOX", (0, 0), (-1, -1), 1.2, badge_border),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(risk_box)
    story.append(Spacer(1, 8))

    # Patient & Vitals Grid
    story.append(Paragraph("PATIENT DEMOGRAPHICS & VITALS", section_hdr))
    demo_rows = [
        ["Patient ID", _safe(patient.get("patient_id")), "Full Name", _safe(patient.get("full_name"))],
        ["Age / Sex", f"{_safe(patient.get('age'))} yrs / {_safe(patient.get('gender'))}", "Blood Group", _safe(patient.get("blood_group"))],
        ["Mobile", _safe(patient.get("mobile")), "City / State", f"{_safe(patient.get('city'))}, {_safe(patient.get('state'))}"],
        ["Height / Weight", f"{_safe(patient.get('height'), ' cm')} / {_safe(patient.get('weight'), ' kg')}", "BMI", _safe(patient.get("bmi"))],
        ["Vitals BP / HR", f"{_safe(patient.get('blood_pressure'))} / {_safe(patient.get('heart_rate'), ' bpm')}", "Lifestyle Risks", f"Diabetes: {_safe(patient.get('diabetes'))} | Smoke: {_safe(patient.get('smoking'))}"],
    ]
    demo_table = Table(demo_rows, colWidths=[33 * mm, 56 * mm, 33 * mm, 56 * mm])
    demo_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(demo_table)

    # Clinical Parameters Table
    story.append(Paragraph("CARDIAC BIOMARKERS & CLINICAL PARAMETERS", section_hdr))
    clin_rows = [
        ["Parameter", "Recorded Value", "Parameter", "Recorded Value"],
        ["Chest Pain Type", _safe(patient.get("cp")), "Resting ECG", _safe(patient.get("restecg"))],
        ["Resting BP", _safe(patient.get("trestbps"), " mmHg"), "Max Heart Rate", _safe(patient.get("thalach"), " bpm")],
        ["Cholesterol", _safe(patient.get("chol"), " mg/dl"), "Exercise Angina", _safe(patient.get("exang"))],
        ["Fasting Blood Sugar > 120", _safe(patient.get("fbs")), "ST Depression (Oldpeak)", _safe(patient.get("oldpeak"))],
        ["ST Segment Slope", _safe(patient.get("slope")), "Major Vessels (CA)", _safe(patient.get("ca"))],
        ["Thalassemia", _safe(patient.get("thal")), "Family History", _safe(patient.get("family_history"))],
    ]
    clin_table = Table(clin_rows, colWidths=[45 * mm, 44 * mm, 45 * mm, 44 * mm])
    clin_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(clin_table)

    # Explainable AI Top Factors
    story.append(Paragraph("EXPLAINABLE AI (XAI) — TOP RISK DRIVERS", section_hdr))
    if xai_drivers:
        xai_rows = [["Clinical Feature", "Patient Value", "Risk Impact", "Interpretation"]]
        for item in xai_drivers[:6]:
            sign = "+" if item["impact_pct"] > 0 else ""
            xai_rows.append(
                [
                    item["label"],
                    str(item["value"]),
                    f"{sign}{item['impact_pct']:.1f}%",
                    item["direction"],
                ]
            )
        xai_table = Table(xai_rows, colWidths=[50 * mm, 48 * mm, 32 * mm, 48 * mm])
        xai_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.4),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(xai_table)
    else:
        story.append(Paragraph("Complete clinical screening to compute model-driven feature explanations.", body_style))

    # Tailored Clinical Recommendations
    story.append(Paragraph("PERSONALIZED CLINICAL GUIDANCE", section_hdr))
    for rec in recommendations:
        story.append(Paragraph(f"&bull; {rec}", body_style))
    story.append(Spacer(1, 8))

    # QR Code + Verification Block (In-Memory)
    qr_payload = (
        f"HeartCare-AI | Report: {report_no}\n"
        f"Patient: {_safe(patient.get('full_name'))} ({_safe(patient.get('patient_id'))})\n"
        f"Risk: {prediction} | Prob: {prob_str}\n"
        f"Developer: Ayush Anand"
    )
    qr_img = qrcode.make(qr_payload)
    qr_buf = BytesIO()
    qr_img.save(qr_buf, format="PNG")
    qr_buf.seek(0)

    qr_sig_table = Table(
        [
            [
                Image(qr_buf, width=25 * mm, height=25 * mm),
                Paragraph(
                    "<b>Verification &amp; Sign-Off</b><br/>"
                    "Scan QR code to verify report summary.<br/><br/>"
                    "Attending Cardiologist: _______________________ &nbsp;&nbsp;&nbsp; Date: ____________",
                    body_style,
                ),
            ]
        ],
        colWidths=[30 * mm, 148 * mm],
    )
    qr_sig_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(qr_sig_table)
    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "Disclaimer: HeartCare-AI is a clinical decision-support system and does not replace a licensed physician's diagnosis.<br/>"
            "HeartCare-AI &middot; Developed &amp; Owned by Ayush Anand",
            small_muted,
        )
    )

    doc.build(story)
    return buffer.getvalue()
