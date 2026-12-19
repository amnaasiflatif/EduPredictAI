"""
EduPredict AI - Pakistani Academic Policy Module
================================================

Grading and academic-standing rules used by most HEC-recognised Pakistani
universities (4.0 GPA scale, 75 % attendance rule, probation below CGPA 2.0).

Universities differ slightly in their grade boundaries, so every number lives
in the constants below.  Change them once here and the whole system follows.
"""

# (minimum %, letter, grade points, descriptor)
GRADE_TABLE = [
    (85, "A",  4.00, "Excellent"),
    (80, "A-", 3.67, "Very Good"),
    (75, "B+", 3.33, "Good"),
    (70, "B",  3.00, "Above Average"),
    (65, "B-", 2.67, "Satisfactory"),
    (61, "C+", 2.33, "Fair"),
    (58, "C",  2.00, "Average"),
    (55, "C-", 1.67, "Below Average"),
    (50, "D",  1.00, "Pass (minimum)"),
    (0,  "F",  0.00, "Fail"),
]

DEGREE_LEVELS = {
    "Undergraduate": "Undergraduate (BS / BE / BBA / BSc / LLB / MBBS)",
    "Graduate": "Graduate (MS / MPhil / MBA / LLM)",
    "PhD": "Doctoral (PhD)",
}

# Minimum CGPA needed to graduate / remain in good standing.
MIN_CGPA = {"Undergraduate": 2.00, "Graduate": 3.00, "PhD": 3.00}

ATTENDANCE_MIN = 75            # % attendance required to sit final exams
DEANS_LIST_GPA = 3.50          # semester GPA for the Dean's Honour Roll
CREDIT_HOURS_PER_COURSE = 3    # standard for most Pakistani universities
NORMAL_LOAD_COURSES = (4, 6)   # usual semester load (min, max courses)


def percentage_to_grade(percentage):
    """Return (letter, grade_points, descriptor) for a percentage mark."""
    pct = max(0.0, min(100.0, float(percentage)))
    for floor, letter, points, desc in GRADE_TABLE:
        if pct >= floor:
            return letter, points, desc
    return "F", 0.0, "Fail"


def gpa_to_letter(gpa):
    """Nearest letter grade for a GPA (used for display only)."""
    gpa = max(0.0, min(4.0, float(gpa)))
    best = min(GRADE_TABLE, key=lambda row: abs(row[2] - gpa))
    return best[1]


def gpa_to_percentage_band(gpa):
    gpa = max(0.0, min(4.0, float(gpa)))
    best = min(GRADE_TABLE, key=lambda row: abs(row[2] - gpa))
    floor = best[0]
    idx = GRADE_TABLE.index(best)
    ceiling = 100 if idx == 0 else GRADE_TABLE[idx - 1][0] - 1
    return f"{floor}-{ceiling}%"


def academic_standing(cgpa, degree_level="Undergraduate", semester_gpa=None):
    """
    Classify a student's academic standing.

    Returns a dict: label, tone (good | watch | alert), detail, minimum_cgpa
    """
    minimum = MIN_CGPA.get(degree_level, 2.0)
    cgpa = float(cgpa)

    if semester_gpa is not None and semester_gpa >= DEANS_LIST_GPA and cgpa >= minimum:
        return {
            "label": "Dean's Honour Roll",
            "tone": "good",
            "detail": f"Semester GPA {semester_gpa:.2f} meets the {DEANS_LIST_GPA:.2f} honour roll mark.",
            "minimum_cgpa": minimum,
        }
    if cgpa >= minimum + 1.0:
        return {
            "label": "Good Standing (Merit)",
            "tone": "good",
            "detail": f"CGPA {cgpa:.2f} is comfortably above the {minimum:.2f} requirement.",
            "minimum_cgpa": minimum,
        }
    if cgpa >= minimum + 0.25:
        return {
            "label": "Good Standing",
            "tone": "good",
            "detail": f"CGPA {cgpa:.2f} meets the {minimum:.2f} requirement.",
            "minimum_cgpa": minimum,
        }
    if cgpa >= minimum:
        return {
            "label": "Satisfactory - Close to Limit",
            "tone": "watch",
            "detail": (f"CGPA {cgpa:.2f} is only {cgpa - minimum:.2f} above the "
                       f"{minimum:.2f} minimum; one weak semester can trigger probation."),
            "minimum_cgpa": minimum,
        }
    return {
        "label": "Academic Probation",
        "tone": "alert",
        "detail": (f"CGPA {cgpa:.2f} is below the {minimum:.2f} minimum. "
                   "Consecutive probation semesters may lead to dismissal under university rules."),
        "minimum_cgpa": minimum,
    }


def semester_load_status(courses_registered):
    low, high = NORMAL_LOAD_COURSES
    if courses_registered <= 0:
        return "No registration"
    if courses_registered < low:
        return "Reduced load"
    if courses_registered > high:
        return "Overload"
    return "Normal load"
