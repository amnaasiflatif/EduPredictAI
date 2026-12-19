"""
EduPredict AI - Student Success Advisory Module
===============================================

Produces a structured, university-style intervention plan.  Every action
names the responsible office, a timeline and the reason it was raised, using
the offices and processes found at Pakistani universities (Academic Advisor,
HOD, Examination Office, Student Affairs, Accounts & Scholarships Office,
Counselling Centre, Hostel Warden).
"""

import pandas as pd

PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}

EDU_LEVELS = {
    0: "No formal schooling", 1: "Primary / Middle", 2: "Matric (SSC)",
    3: "Intermediate (HSSC)", 4: "Bachelor's", 5: "Master's / PhD",
}

SUBJECT_SUPPORT = {
    "Computer Science": "programming-lab tutorials and a peer mentor from a senior batch",
    "Engineering": "mathematics / circuits problem-solving sessions run by teaching assistants",
    "Medicine": "structured group-study blocks and past-paper practice with a senior student",
    "Law": "a legal-writing clinic and case-brief practice with faculty",
    "Business Administration": "quantitative-methods tutoring (accounting, statistics, finance)",
    "Economics": "mathematics and statistics tutoring for economics courses",
    "Natural Sciences": "problem-solving sessions and laboratory skills support",
    "Social Sciences": "academic-writing and research-methods support",
    "Education": "academic-writing support and teaching-practice mentoring",
    "Arts": "writing-centre support and portfolio feedback sessions",
}


def _val(d, key, default=None):
    v = d.get(key, default)
    return default if v is None or (isinstance(v, float) and pd.isna(v)) else v


def _action(priority, category, action, owner, timeline, reason):
    return {
        "priority": priority, "category": category, "action": action,
        "owner": owner, "timeline": timeline, "reason": reason,
    }


def generate_recommendations(student, result):
    """
    student : dict in the form schema (see src.predict.FORM_COLUMNS)
    result  : dict returned by predict_student()
    Returns {"summary": str, "actions": [..], "strengths": [..]}
    """
    actions, strengths = [], []
    p = result["dropout_probability"]
    level = result["risk_level"]
    cgpa = result["cgpa"]
    standing = result["standing"]
    group = _val(student, "program_group", "")
    later = result["stage"] == "later_stage"

    # latest semester snapshot
    n = 2 if later else 1
    reg = _val(student, f"s{n}_registered", 0) or 0
    passed = _val(student, f"s{n}_passed", 0) or 0
    absent = _val(student, f"s{n}_absent", 0) or 0
    gpa = _val(student, f"s{n}_gpa")
    failed = max(0, reg - passed)
    pass_rate = passed / reg if reg else 0

    # ---------------------------------------------------------- overall
    if level == "High":
        actions.append(_action(
            "Critical", "Case Management",
            "Open an early-alert case and hold a one-to-one meeting with the Academic Advisor "
            "to agree a written Academic Recovery Plan with measurable targets for the "
            "coming semester. Review progress weekly for the first four weeks.",
            "Academic Advisor", "Within 7 days",
            f"Predicted dropout probability is {p:.0%} ({result['stage_title']})."))
        actions.append(_action(
            "High", "Family Engagement",
            "With the student's consent, invite the parent / guardian for a counselling "
            "session so that academic, financial and personal barriers are understood "
            "and supported at home.",
            "Head of Department / Student Affairs", "Within 14 days",
            "Family involvement is a strong retention factor in Pakistani universities."))
    elif level == "Moderate":
        actions.append(_action(
            "Medium", "Progress Monitoring",
            "Schedule an advisor check-in and a mid-semester progress review. Share the "
            "student's course-wise standing and agree two or three concrete improvement goals.",
            "Academic Advisor", "Within 14 days",
            f"Predicted dropout probability is {p:.0%}; early support is most effective at this stage."))
    else:
        actions.append(_action(
            "Low", "Routine Advising",
            "Continue routine semester advising and remind the student of tutoring, "
            "library and career-services facilities.",
            "Academic Advisor", "Next advising cycle",
            f"Predicted dropout probability is low ({p:.0%})."))

    # ---------------------------------------------------------- academic standing
    if standing["tone"] == "alert":
        actions.append(_action(
            "Critical", "Academic Probation",
            f"CGPA {cgpa:.2f} is below the {standing['minimum_cgpa']:.2f} requirement. "
            "Place the student on a probation plan: reduced course load (4 courses), "
            "mandatory advisor meetings, and a target semester GPA of at least 2.50 "
            "to return to good standing.",
            "Head of Department / Examination Office", "Before next registration",
            "Consecutive probation semesters can lead to dismissal under university rules."))
    elif standing["tone"] == "watch":
        actions.append(_action(
            "High", "Academic Standing",
            f"CGPA {cgpa:.2f} is close to the {standing['minimum_cgpa']:.2f} limit. "
            "Set a semester GPA target of 2.50 or higher and review it at mid-term.",
            "Academic Advisor", "Within 14 days",
            "One weak semester could trigger probation."))

    if reg and pass_rate < 0.5:
        actions.append(_action(
            "High", "Academic Support",
            f"The student passed only {passed} of {reg} registered courses. Meet each course "
            f"instructor to identify weak topics, then arrange {SUBJECT_SUPPORT.get(group, 'subject tutoring')}.",
            "Course Instructors / Department", "Within 10 days",
            f"Course completion is {pass_rate:.0%} in the latest semester."))
    elif reg and pass_rate < 0.8:
        actions.append(_action(
            "Medium", "Academic Support",
            "Offer subject tutoring or peer-learning sessions for the courses that were not "
            "passed and track results in the next quiz and mid-term.",
            "Department / Peer Tutoring Programme", "Within 3 weeks",
            f"Course completion is {pass_rate:.0%} in the latest semester."))

    if failed >= 1:
        actions.append(_action(
            "Medium", "Course Repeat Planning",
            f"Plan the repeat or grade-improvement of {failed} failed course(s) according to "
            "university policy, and avoid combining several repeats with a full new load.",
            "Academic Advisor / Examination Office", "Before next registration",
            "Unresolved failed courses delay graduation and increase dropout risk."))

    if later:
        s1, s2 = _val(student, "s1_gpa"), _val(student, "s2_gpa")
        if s1 is not None and s2 is not None and s2 <= s1 - 0.5:
            actions.append(_action(
                "High", "Performance Decline",
                f"Semester GPA fell from {s1:.2f} to {s2:.2f}. Discuss what changed (health, family, "
                "finances, work commitments or course difficulty) and refer to the Counselling "
                "Centre if personal factors are involved.",
                "Academic Advisor / Counselling Centre", "Within 10 days",
                "A sharp GPA decline between semesters is an early sign of disengagement."))
        if (_val(student, "s2_registered", 0) or 0) == 0:
            actions.append(_action(
                "Critical", "Registration",
                "No courses are registered for the second semester. Contact the student "
                "immediately to find out whether a semester freeze, fee issue or withdrawal "
                "is involved and explain the options available.",
                "Registrar's Office / Academic Advisor", "Within 3 days",
                "Non-registration is the strongest practical indicator of dropout."))

    # ---------------------------------------------------------- attendance
    if absent > 0:
        actions.append(_action(
            "High", "Attendance",
            f"The student has attendance shortage (below 75 %) in {int(absent)} course(s) and "
            "may be barred from final examinations. Meet the instructors, explain the "
            "attendance-condonation or medical-leave procedure where it applies, and agree "
            "an attendance contract.",
            "Course Instructors / Examination Office", "Within 7 days",
            "Attendance shortage leads directly to exam ineligibility and failed courses."))

    # ---------------------------------------------------------- finance
    if _val(student, "fee_defaulter", 0) == 1:
        actions.append(_action(
            "High", "Financial Support",
            "Refer the student to the Accounts and Scholarships Office to discuss fee instalments "
            "or a fee-concession request, and check eligibility for need-based support such as "
            "the HEC Need-Based Scholarship, Ehsaas Undergraduate Scholarship, provincial "
            "programmes (e.g. PEEF in Punjab) and the university endowment or Zakat fund.",
            "Accounts & Scholarships Office", "Within 7 days",
            "Outstanding fees are one of the clearest predictors of dropout."))
        if _val(student, "scholarship", 0) == 0 and cgpa >= 2.5:
            actions.append(_action(
                "Medium", "Scholarship",
                "The student has a satisfactory CGPA but no scholarship. Review merit-based "
                "scholarship and fee-waiver eligibility for the coming semester.",
                "Scholarships Office", "Before next fee deadline",
                "A satisfactory academic record combined with fee difficulty is a retention opportunity."))

    # ---------------------------------------------------------- background
    father, mother = _val(student, "father_edu"), _val(student, "mother_edu")
    if father is not None and mother is not None and max(father, mother) <= 1:
        actions.append(_action(
            "Medium", "First-Generation Support",
            "Assign a faculty or senior-student mentor, and include the student in orientation "
            "and study-skills workshops. First-generation students often lack informal "
            "guidance about university systems.",
            "Student Affairs / Mentoring Programme", "Within 3 weeks",
            "Neither parent has studied beyond middle school."))

    prior = _val(student, "prior_marks_pct")
    if prior is not None and prior < 60 and level != "Low":
        actions.append(_action(
            "Medium", "Foundation Skills",
            "Recommend bridging support in mathematics / English academic skills and a "
            "study-skills workshop (time management, note-taking, exam preparation).",
            "Learning Support Centre", "Within 4 weeks",
            f"Intermediate / A-level marks were {prior:.0f} %."))

    if _val(student, "hostel_resident", 0) == 1 and level == "High":
        actions.append(_action(
            "Medium", "Residential Support",
            "Ask the Hostel Warden to check on the student's attendance, routine and well-being "
            "and report any concerns to the advisor.",
            "Hostel Warden / Student Affairs", "Within 7 days",
            "Students living away from home are more exposed to isolation and financial strain."))

    if _val(student, "evening_programme", 0) == 1 and level != "Low":
        actions.append(_action(
            "Medium", "Working-Student Flexibility",
            "Offer weekend or recorded-lecture options and extended consultation hours for "
            "evening-programme students who balance study with work.",
            "Department / Coordinator Evening Programme", "Within 3 weeks",
            "Evening-programme students face higher time pressure."))

    if level in ("High", "Moderate"):
        actions.append(_action(
            "High" if level == "High" else "Medium", "Well-being",
            "Offer a confidential session with the Counselling Centre to discuss stress, "
            "motivation and personal circumstances.",
            "Counselling Centre", "Within 14 days",
            "Academic difficulty is frequently linked with stress or personal challenges."))

    # ---------------------------------------------------------- strengths
    if cgpa >= 3.5:
        strengths.append("Excellent academic record: eligible for merit scholarships and Dean's Honour Roll consideration.")
    elif cgpa >= 3.0:
        strengths.append("Strong CGPA that provides a good buffer above the graduation requirement.")
    if reg and pass_rate == 1.0:
        strengths.append("Passed every registered course in the latest semester.")
    if absent == 0 and reg:
        strengths.append("No attendance shortage reported.")
    if _val(student, "scholarship", 0) == 1:
        strengths.append("Receives scholarship support, which reduces financial risk.")
    if level == "Low":
        actions.append(_action(
            "Low", "Growth Opportunities",
            "Encourage participation in research assistantships, internships, "
            "student societies and peer tutoring, which strengthen both retention and employability.",
            "Career Services / Department", "This semester",
            "Low-risk students benefit from stretch opportunities."))

    actions.sort(key=lambda a: PRIORITY_ORDER[a["priority"]])

    summary = (
        f"{result['stage_title']}: the model estimates a {p:.0%} probability of dropout "
        f"({level} risk). Current CGPA is {cgpa:.2f} ({standing['label']}). "
    )
    if result.get("drivers"):
        top = [d["factor"] for d in result["drivers"][:2] if d["impact"] > 0.02]
        if top:
            summary += "The main factors raising the risk are: " + " and ".join(top).lower() + ". "
    summary += ("This is a decision-support estimate and should be reviewed together with "
                "the student by an academic advisor.")
    return {"summary": summary, "actions": actions, "strengths": strengths}


if __name__ == "__main__":
    from src.predict import predict_student
    demo = {
        "program_group": "Computer Science", "degree_level": "Undergraduate",
        "current_semester": 2, "age": 20, "hostel_resident": 1, "scholarship": 0,
        "fee_defaulter": 1, "evening_programme": 0, "admission_merit_pct": 58,
        "prior_marks_pct": 55, "mother_edu": 1, "father_edu": 1,
        "s1_registered": 6, "s1_passed": 3, "s1_absent": 1, "s1_gpa": 1.4,
        "s2_registered": 5, "s2_passed": 2, "s2_absent": 2, "s2_gpa": 0.9,
    }
    res = predict_student(demo)
    plan = generate_recommendations(demo, res)
    print(plan["summary"])
    for a in plan["actions"]:
        print(f"[{a['priority']}] {a['category']} - {a['owner']} - {a['timeline']}")
