"""
pdf_report.py
-------------
Generates a polished, single-student PDF report (risk score, prediction,
confidence, SHAP explanation, and intervention recommendations) using
ReportLab. Used by the /report/<id>.pdf Flask route.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from datetime import datetime

NAVY = colors.HexColor("#1B2A4A")
TEAL = colors.HexColor("#0F8B8D")
DANGER = colors.HexColor("#C0392B")
WARNING = colors.HexColor("#D98E04")
SUCCESS = colors.HexColor("#1E8449")
LIGHT_GREY = colors.HexColor("#F4F6F8")

BAND_COLOR = {"danger": DANGER, "warning": WARNING, "success": SUCCESS}


def build_pdf_report(result: dict, output_path: str, feature_descriptions: dict = None):
    feature_descriptions = feature_descriptions or {}
    doc = SimpleDocTemplate(
        output_path, pagesize=letter,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], textColor=NAVY, fontSize=20, spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "Subtitle", parent=styles["Normal"], textColor=colors.grey, fontSize=10, spaceAfter=14
    )
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=NAVY, spaceBefore=14, spaceAfter=6)
    body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=10, leading=14)
    small = ParagraphStyle("Small", parent=styles["Normal"], fontSize=8, textColor=colors.grey)

    elements = []

    elements.append(Paragraph("Student Success Prediction Report", title_style))
    elements.append(Paragraph(
        f"Generated {datetime.now().strftime('%B %d, %Y at %H:%M')} &nbsp;|&nbsp; "
        f"Report ID: {result['id']} &nbsp;|&nbsp; Model: {result['model_name']}",
        subtitle_style
    ))
    elements.append(HRFlowable(width="100%", color=NAVY, thickness=1.2))

    # --- Prediction summary box ---------------------------------------------------
    band_color = BAND_COLOR.get(result["risk_band_class"], NAVY)
    summary_data = [
        ["Predicted Outcome", "Risk Score", "Confidence", "Risk Level"],
        [
            result["prediction"],
            f"{result['risk_score']:.0f} / 100",
            f"{result['confidence']:.1f}%",
            result["risk_band"],
        ],
    ]
    summary_table = Table(summary_data, colWidths=[1.6 * inch] * 4)
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 1), (-1, 1), LIGHT_GREY),
        ("TEXTCOLOR", (3, 1), (3, 1), band_color),
        ("FONTNAME", (3, 1), (3, 1), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.white),
    ]))
    elements.append(Spacer(1, 10))
    elements.append(summary_table)

    # --- Probability breakdown ---------------------------------------------------
    elements.append(Paragraph("Class Probabilities", h2))
    prob_data = [["Outcome", "Probability"]]
    for cls, p in result["probabilities"].items():
        prob_data.append([cls, f"{p:.1f}%"])
    prob_table = Table(prob_data, colWidths=[3 * inch, 2 * inch])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(prob_table)

    # --- SHAP explanation ---------------------------------------------------
    elements.append(Paragraph("Why This Prediction? (SHAP Explanation)", h2))
    elements.append(Paragraph(result["narrative"].replace("\n", "<br/>").replace("**", ""), body))
    elements.append(Spacer(1, 8))

    contrib_data = [["Feature", "Value", "Impact", "Direction"]]
    for c in result["contributions"]:
        contrib_data.append([
            c["description"].capitalize(),
            f"{c['raw_value']:.2f}",
            f"{c['shap_value']:.3f}",
            "▲ Increases risk" if c["direction"] == "increases" else "▼ Decreases risk",
        ])
    contrib_table = Table(contrib_data, colWidths=[2.6 * inch, 0.9 * inch, 0.9 * inch, 1.6 * inch])
    contrib_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(contrib_table)

    # --- Recommendations ---------------------------------------------------
    elements.append(Paragraph("Personalized Intervention Recommendations", h2))
    prio_hex = {"High": "#C0392B", "Medium": "#D98E04", "Low": "#1E8449"}
    for rec in result["recommendations"]:
        color_hex = prio_hex.get(rec["priority"], "#1B2A4A")
        elements.append(Paragraph(
            f'<font color="{color_hex}"><b>[{rec["priority"]}] {rec["category"]}</b></font> '
            f'&mdash; <b>{rec["title"]}</b>',
            body
        ))
        elements.append(Paragraph(rec["detail"], body))
        elements.append(Spacer(1, 6))

    elements.append(Spacer(1, 16))
    elements.append(HRFlowable(width="100%", color=colors.grey, thickness=0.5))
    elements.append(Paragraph(
        "This report is generated by an AI model and is intended to support, not replace, "
        "the professional judgment of academic advisors and counselors.",
        small
    ))

    doc.build(elements)
    return output_path
