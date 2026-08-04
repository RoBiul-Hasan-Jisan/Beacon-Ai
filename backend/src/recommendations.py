"""
recommendations.py
-------------------
Rule-based (and SHAP-informed) generator of personalized intervention
recommendations for students flagged as at-risk (predicted Dropout, or
predicted Enrolled/Graduate with a high risk score).

The rules encode common, evidence-aligned academic-advising practice:
financial hardship -> financial aid office; low approved units / low
grades -> tutoring & academic coaching; low first-semester engagement ->
early-alert outreach; older non-traditional students -> flexible scheduling
support; etc. This is intentionally transparent and editable — a real
institution would tune thresholds against its own historical data.
"""

from dataclasses import dataclass, field


@dataclass
class Recommendation:
    category: str
    priority: str  # "High" | "Medium" | "Low"
    title: str
    detail: str


# Feature-name constants (must match the raw UCI column names exactly)
F_TUITION = "Tuition fees up to date"
F_DEBTOR = "Debtor"
F_SCHOLARSHIP = "Scholarship holder"
F_1ST_APPROVED = "Curricular units 1st sem (approved)"
F_2ND_APPROVED = "Curricular units 2nd sem (approved)"
F_1ST_ENROLLED = "Curricular units 1st sem (enrolled)"
F_2ND_ENROLLED = "Curricular units 2nd sem (enrolled)"
F_1ST_GRADE = "Curricular units 1st sem (grade)"
F_2ND_GRADE = "Curricular units 2nd sem (grade)"
F_1ST_EVAL = "Curricular units 1st sem (evaluations)"
F_2ND_EVAL = "Curricular units 2nd sem (evaluations)"
F_AGE = "Age at enrollment"
F_DISPLACED = "Displaced"
F_SPECIAL_NEEDS = "Educational special needs"
F_ADMISSION_GRADE = "Admission grade"


def generate_recommendations(raw_features: dict, predicted_class: str, risk_score: float):
    """
    raw_features: dict of {feature_name: raw (unscaled) value} for one student,
                  using the ORIGINAL UCI units (not scaled).
    predicted_class: "Dropout" | "Enrolled" | "Graduate"
    risk_score: 0-100 risk-of-dropout score (see app.py for derivation)

    Returns a list[Recommendation] sorted by priority (High -> Low).
    """
    recs = []
    g = lambda k, default=0: raw_features.get(k, default)

    # ---- Financial risk -----------------------------------------------
    if g(F_TUITION) == 0 or g(F_DEBTOR) == 1:
        recs.append(Recommendation(
            category="Financial Support",
            priority="High",
            title="Refer to Financial Aid Office",
            detail=("Outstanding tuition / debtor status detected. Schedule a meeting with "
                    "financial aid to discuss payment plans, emergency grants, or scholarship "
                    "eligibility before the balance affects academic standing."),
        ))
    if g(F_SCHOLARSHIP) == 0 and g(F_TUITION) == 0:
        recs.append(Recommendation(
            category="Financial Support",
            priority="Medium",
            title="Screen for Scholarship / Grant Eligibility",
            detail="Student is not currently a scholarship holder — proactively screen for "
                   "need-based or merit-based aid programs.",
        ))

    # ---- Academic performance -------------------------------------------
    low_1st_grade = g(F_1ST_GRADE) > 0 and g(F_1ST_GRADE) < 10
    low_2nd_grade = g(F_2ND_GRADE) > 0 and g(F_2ND_GRADE) < 10
    if low_1st_grade or low_2nd_grade:
        recs.append(Recommendation(
            category="Academic Support",
            priority="High",
            title="Enroll in Tutoring / Academic Coaching",
            detail="Semester grade average is below a 10/20 passing threshold. Recommend "
                   "peer tutoring, study-skills workshops, and a check-in with the course "
                   "instructor(s) to identify specific knowledge gaps.",
        ))

    enrolled_1 = g(F_1ST_ENROLLED)
    approved_1 = g(F_1ST_APPROVED)
    enrolled_2 = g(F_2ND_ENROLLED)
    approved_2 = g(F_2ND_APPROVED)
    pass_rate_1 = (approved_1 / enrolled_1) if enrolled_1 else None
    pass_rate_2 = (approved_2 / enrolled_2) if enrolled_2 else None

    if (pass_rate_1 is not None and pass_rate_1 < 0.5) or (pass_rate_2 is not None and pass_rate_2 < 0.5):
        recs.append(Recommendation(
            category="Academic Support",
            priority="High",
            title="Academic Probation Check-In",
            detail="Fewer than half of enrolled course units were passed in at least one "
                   "semester. Recommend a structured academic-recovery plan with reduced "
                   "course load and regular advisor check-ins.",
        ))

    if g(F_1ST_EVAL, None) is not None and g(F_1ST_EVAL) == 0:
        recs.append(Recommendation(
            category="Engagement",
            priority="High",
            title="Early-Alert Outreach — No Evaluations Taken",
            detail="No first-semester evaluations were recorded, a strong early indicator of "
                   "disengagement. Trigger an immediate early-alert outreach call/email.",
        ))

    # ---- Course load ------------------------------------------------------
    if enrolled_1 >= 7 or enrolled_2 >= 7:
        recs.append(Recommendation(
            category="Academic Support",
            priority="Medium",
            title="Review Course Load",
            detail="Course load is on the higher end. Discuss whether a reduced, more "
                   "sustainable course load would improve pass rates and wellbeing.",
        ))

    # ---- Non-traditional / life-circumstance factors -----------------------
    if g(F_AGE) >= 25:
        recs.append(Recommendation(
            category="Student Life",
            priority="Medium",
            title="Connect with Non-Traditional Student Services",
            detail="Older/non-traditional student profile. Recommend flexible scheduling, "
                   "evening/online course options, and peer groups for adult learners.",
        ))

    if g(F_DISPLACED) == 1:
        recs.append(Recommendation(
            category="Student Life",
            priority="Medium",
            title="Displaced-Student Support Services",
            detail="Student is flagged as displaced. Connect with housing/relocation support "
                   "and counseling services to address settling-in challenges.",
        ))

    if g(F_SPECIAL_NEEDS) == 1:
        recs.append(Recommendation(
            category="Accessibility",
            priority="High",
            title="Confirm Accommodations Are Active",
            detail="Student has declared special educational needs. Verify that accessibility "
                   "accommodations are set up and being used in current courses.",
        ))

    if g(F_ADMISSION_GRADE) and g(F_ADMISSION_GRADE) < 120:
        recs.append(Recommendation(
            category="Academic Support",
            priority="Low",
            title="Foundational Skills Review",
            detail="Admission grade is on the lower end relative to typical cohorts. A "
                   "foundational-skills bridge course may help close preparation gaps.",
        ))

    # ---- Overall risk-driven general recommendation -------------------------
    if predicted_class == "Dropout" or risk_score >= 70:
        recs.insert(0, Recommendation(
            category="Advising",
            priority="High",
            title="Schedule Immediate 1:1 Advising Session",
            detail=f"Model-estimated dropout risk is {risk_score:.0f}/100. Prioritize a "
                    "personal check-in within the next week to understand barriers and "
                    "co-create a retention plan.",
        ))
    elif risk_score >= 40:
        recs.append(Recommendation(
            category="Advising",
            priority="Medium",
            title="Proactive Advising Check-In",
            detail=f"Model-estimated dropout risk is {risk_score:.0f}/100 (moderate). "
                    "Recommend a routine advising touchpoint this semester.",
        ))

    if not recs:
        recs.append(Recommendation(
            category="Advising",
            priority="Low",
            title="Continue Standard Monitoring",
            detail="No major risk factors detected. Continue routine academic monitoring.",
        ))

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recs.sort(key=lambda r: priority_order.get(r.priority, 3))
    return recs
