"""
EduPredict AI - Feature Engineering Module
==========================================

Turns the unified student record (see data_integration.py) into the final
model inputs for each prediction stage.

Stages
------
early_warning : profile + Semester 1 record   (predict after first semester)
later_stage   : profile + Semester 1 + 2      (predict after second semester)

The same functions are used for training and for live prediction, which
guarantees that the application scores students exactly the way the models
were trained.
"""

import numpy as np
import pandas as pd

STAGES = {
    "early_warning": {
        "title": "Early Warning (after Semester 1)",
        "semesters": [1],
        "cgpa_col": "cgpa_s1",
    },
    "later_stage": {
        "title": "Progress Review (after Semester 2)",
        "semesters": [1, 2],
        "cgpa_col": "cgpa_s2",
    },
}

PROFILE_NUMERIC = [
    "age", "scholarship", "hostel_resident", "admission_merit_pct",
    "prior_marks_pct", "fee_defaulter", "evening_programme",
    "mother_edu", "father_edu",
]
CATEGORICAL = ["program_group"]

SEMESTER_BASE = [
    "courses_registered", "courses_passed", "courses_absent",
    "semester_gpa", "pass_rate", "absent_rate", "failed_courses",
]


def _col(n, name):
    return f"sem{n}_{name}"


def add_engineered_features(df, stage):
    """
    Return a copy of ``df`` with the engineered columns for ``stage``.
    Missing values stay missing; imputation happens later in the pipeline.
    """
    cfg = STAGES[stage]
    df = df.copy()

    # Make sure every raw semester column exists (NaN if not supplied).
    for n in cfg["semesters"]:
        for name in SEMESTER_BASE:
            if _col(n, name) not in df.columns:
                df[_col(n, name)] = np.nan

    # Derived rates are recomputed so live data can never be inconsistent.
    for n in cfg["semesters"]:
        reg = df[_col(n, "courses_registered")]
        passed = df[_col(n, "courses_passed")]
        absent = df[_col(n, "courses_absent")]
        safe = reg.where(reg > 0)
        df[_col(n, "pass_rate")] = (passed / safe).where(reg.notna(), np.nan)
        df[_col(n, "pass_rate")] = df[_col(n, "pass_rate")].where(reg != 0, 0.0)
        df[_col(n, "absent_rate")] = (absent / safe).where(reg.notna(), np.nan)
        df[_col(n, "absent_rate")] = df[_col(n, "absent_rate")].where(reg != 0, 0.0)
        df[_col(n, "failed_courses")] = (reg - passed).clip(lower=0)

    df["cgpa"] = df[cfg["cgpa_col"]]

    # Academic warning flags (Pakistani probation line = CGPA 2.0).
    df["below_probation_line"] = (df["cgpa"] < 2.0).astype(float).where(df["cgpa"].notna())
    df["no_course_passed_s1"] = (
        (df["sem1_courses_passed"] == 0) & (df["sem1_courses_registered"] > 0)
    ).astype(float).where(df["sem1_courses_registered"].notna())
    df["gpa_x_pass_rate_s1"] = df["sem1_semester_gpa"] * df["sem1_pass_rate"]

    if 2 in cfg["semesters"]:
        r1, r2 = df["sem1_courses_registered"], df["sem2_courses_registered"]
        p1, p2 = df["sem1_courses_passed"], df["sem2_courses_passed"]
        total_reg = r1 + r2
        df["overall_pass_rate"] = ((p1 + p2) / total_reg.where(total_reg > 0))
        df["gpa_trend"] = df["sem2_semester_gpa"] - df["sem1_semester_gpa"]
        df["pass_rate_trend"] = df["sem2_pass_rate"] - df["sem1_pass_rate"]
        df["load_change"] = r2 - r1
        df["total_failed_courses"] = df["sem1_failed_courses"] + df["sem2_failed_courses"]
        df["no_registration_s2"] = (r2 == 0).astype(float).where(r2.notna())
        df["gpa_x_pass_rate_s2"] = df["sem2_semester_gpa"] * df["sem2_pass_rate"]

    return df


def feature_lists(stage):
    """Return (numeric_columns, categorical_columns) used by the model."""
    cfg = STAGES[stage]
    numeric = list(PROFILE_NUMERIC) + ["cgpa"]
    for n in cfg["semesters"]:
        numeric += [_col(n, c) for c in SEMESTER_BASE]
    numeric += ["below_probation_line", "no_course_passed_s1", "gpa_x_pass_rate_s1"]
    if 2 in cfg["semesters"]:
        numeric += [
            "overall_pass_rate", "gpa_trend", "pass_rate_trend", "load_change",
            "total_failed_courses", "no_registration_s2", "gpa_x_pass_rate_s2",
        ]
    return numeric, list(CATEGORICAL)


def model_input_columns(stage):
    numeric, categorical = feature_lists(stage)
    return numeric + categorical
