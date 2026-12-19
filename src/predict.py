"""
EduPredict AI - Prediction Module
=================================

Accepts a student record written in Pakistani university terms (4.0 GPA,
courses registered/passed, attendance shortage, fee status ...), converts it
to the unified model schema, and returns the dropout probability, risk level
and the main factors behind the score.

The same code path serves the single-student form and the batch upload.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import STAGES  # noqa: E402  (needed for unpickling)
from src.pakistan_grading import academic_standing  # noqa: E402
from src.preprocessing import TRAIN_PATH  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Student form schema (also the batch-upload template)
# ---------------------------------------------------------------------------
PROGRAM_GROUPS = [
    "Arts", "Business Administration", "Computer Science", "Economics",
    "Education", "Engineering", "Law", "Medicine", "Natural Sciences",
    "Social Sciences",
]

FORM_COLUMNS = [
    "student_id", "name", "university", "programme", "program_group",
    "degree_level", "current_semester", "age", "gender", "hostel_resident",
    "scholarship", "fee_defaulter", "evening_programme", "admission_merit_pct",
    "prior_marks_pct", "mother_edu", "father_edu",
    "s1_registered", "s1_passed", "s1_absent", "s1_gpa",
    "s2_registered", "s2_passed", "s2_absent", "s2_gpa",
]

REQUIRED_FORM = [
    "program_group", "age", "s1_registered", "s1_passed", "s1_gpa",
]


def stage_for_semester(completed_semesters):
    return "early_warning" if int(completed_semesters) <= 1 else "later_stage"


@lru_cache(maxsize=4)
def load_stage(stage):
    path = MODELS_DIR / f"{stage}_pipeline.joblib"
    meta_path = MODELS_DIR / f"{stage}_metadata.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path.name}. Run  python -m src.preprocessing  "
            "and  python -m src.train  first."
        )
    return joblib.load(path), json.loads(meta_path.read_text())


@lru_cache(maxsize=1)
def _healthy_reference():
    """Typical graduate profile, used to explain which factors raise risk."""
    train = pd.read_csv(TRAIN_PATH)
    grads = train[(train["target"] == 1) & (train["source"] == "Portugal")]
    reference = {}
    for col in grads.columns:
        values = grads[col].dropna()
        if values.empty:
            continue
        if pd.api.types.is_numeric_dtype(values):
            reference[col] = float(values.median())
        else:
            reference[col] = values.mode().iloc[0]
    return reference


# ---------------------------------------------------------------------------
# Form -> unified record
# ---------------------------------------------------------------------------
def _num(series):
    return pd.to_numeric(series, errors="coerce")


def _gpa_of_passed_courses(gpa, registered, passed):
    """
    Pakistani semester GPA counts failed courses as 0.0.  The training data
    stores the average grade of *passed* courses, so the GPA is rescaled:
        GPA_passed = GPA x registered / passed   (capped at 4.0)
    """
    gpa, registered, passed = (np.asarray(x, dtype=float) for x in (gpa, registered, passed))
    with np.errstate(divide="ignore", invalid="ignore"):
        adjusted = np.where(passed > 0, np.minimum(4.0, gpa * registered / passed), 0.0)
    return np.where(np.isnan(gpa) | np.isnan(registered) | np.isnan(passed), np.nan, adjusted)


def build_records(forms):
    """DataFrame in form schema -> DataFrame in unified model schema."""
    f = forms.copy()
    for col in FORM_COLUMNS:
        if col not in f.columns:
            f[col] = np.nan

    rec = pd.DataFrame(index=f.index)
    rec["source"] = "Pakistan"
    rec["age"] = _num(f["age"])
    rec["scholarship"] = _num(f["scholarship"])
    rec["hostel_resident"] = _num(f["hostel_resident"])
    rec["program_group"] = f["program_group"]
    rec["degree_level"] = f["degree_level"]
    rec["admission_merit_pct"] = _num(f["admission_merit_pct"])
    rec["prior_marks_pct"] = _num(f["prior_marks_pct"])
    rec["fee_defaulter"] = _num(f["fee_defaulter"])
    rec["evening_programme"] = _num(f["evening_programme"])
    rec["mother_edu"] = _num(f["mother_edu"])
    rec["father_edu"] = _num(f["father_edu"])

    weights = {}
    for n in (1, 2):
        reg = _num(f[f"s{n}_registered"])
        passed = _num(f[f"s{n}_passed"])
        absent = _num(f[f"s{n}_absent"]).where(reg.notna(), np.nan)
        absent = absent.fillna(0).where(reg.notna(), np.nan)
        gpa = _num(f[f"s{n}_gpa"])
        rec[f"sem{n}_courses_registered"] = reg
        rec[f"sem{n}_courses_passed"] = passed
        rec[f"sem{n}_courses_absent"] = absent
        rec[f"sem{n}_semester_gpa"] = _gpa_of_passed_courses(gpa, reg, passed)
        weights[n] = (reg, gpa)

    rec["cgpa_s1"] = weights[1][1]
    total = weights[1][0].fillna(0) + weights[2][0].fillna(0)
    weighted = weights[1][1].fillna(0) * weights[1][0].fillna(0) \
        + weights[2][1].fillna(0) * weights[2][0].fillna(0)
    rec["cgpa_s2"] = np.where(total > 0, weighted / total.replace(0, np.nan),
                              weights[1][1])
    return rec


# ---------------------------------------------------------------------------
# Risk helpers
# ---------------------------------------------------------------------------
def risk_level(p_dropout, bands):
    if p_dropout >= bands["high_from"]:
        return "High"
    if p_dropout >= bands["low_below"]:
        return "Moderate"
    return "Low"


FACTOR_GROUPS = {
    "Cumulative / semester GPA": ["cgpa_s1", "cgpa_s2", "sem1_semester_gpa", "sem2_semester_gpa"],
    "Courses passed vs registered": [
        "sem1_courses_passed", "sem2_courses_passed"],
    "Attendance shortage / absent from exams": ["sem1_courses_absent", "sem2_courses_absent"],
    "Semester course load": ["sem1_courses_registered", "sem2_courses_registered"],
    "Fee payment status": ["fee_defaulter"],
    "Scholarship support": ["scholarship"],
    "Hostel / living away from home": ["hostel_resident"],
    "Admission merit and prior marks": ["admission_merit_pct", "prior_marks_pct"],
    "Parents' education": ["mother_edu", "father_edu"],
    "Age": ["age"],
    "Evening programme": ["evening_programme"],
    "Degree programme": ["program_group"],
}


def explain_record(pipeline, record, stage, base_probability):
    """
    Model-agnostic local explanation: for each factor group, replace the
    student's values with those of a typical graduate and measure how much
    the dropout probability falls.  A large fall = a strong risk driver.
    """
    reference = _healthy_reference()
    semesters = STAGES[stage]["semesters"]
    drivers = []
    for label, columns in FACTOR_GROUPS.items():
        columns = [c for c in columns if c in record.columns]
        if 2 not in semesters:
            columns = [c for c in columns if "sem2" not in c and c != "cgpa_s2"]
        if not columns:
            continue
        probe = record.copy()
        for col in columns:
            if pd.isna(record.iloc[0][col]) and col not in ("program_group",):
                continue
            if col.endswith("courses_passed"):      # "everything passed"
                probe[col] = record.iloc[0][col.replace("passed", "registered")]
            elif col.endswith("courses_absent"):    # "no attendance shortage"
                probe[col] = 0.0
            else:
                probe[col] = reference[col]
        if all(probe[c].iloc[0] == record[c].iloc[0] or
               (pd.isna(probe[c].iloc[0]) and pd.isna(record[c].iloc[0])) for c in columns):
            continue
        shifted = float(pipeline.predict_proba(probe)[0, 0])
        drivers.append({"factor": label, "impact": base_probability - shifted})
    drivers.sort(key=lambda d: d["impact"], reverse=True)
    return drivers


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def predict_student(form, stage=None, explain=True):
    """Predict one student.  ``form`` is a dict in the form schema."""
    forms = pd.DataFrame([form])
    completed = form.get("current_semester") or 1
    if stage is None:
        stage = stage_for_semester(
            2 if pd.notna(form.get("s2_registered")) else min(int(completed), 2))

    pipeline, meta = load_stage(stage)
    record = build_records(forms)
    probabilities = pipeline.predict_proba(record)[0]
    p_dropout, p_graduate = float(probabilities[0]), float(probabilities[1])
    level = risk_level(p_dropout, meta["risk_bands"])

    cgpa = float(record["cgpa_s2" if stage == "later_stage" else "cgpa_s1"].iloc[0])
    latest_gpa = form.get("s2_gpa") if stage == "later_stage" else form.get("s1_gpa")
    standing = academic_standing(
        cgpa, form.get("degree_level_key", "Undergraduate"),
        None if latest_gpa is None or pd.isna(latest_gpa) else float(latest_gpa))

    result = {
        "stage": stage,
        "stage_title": meta["title"],
        "model": meta["selected_model"],
        "predicted_outcome": "At Risk of Dropout" if p_dropout >= meta["risk_bands"]["high_from"]
        else ("Needs Monitoring" if level == "Moderate" else "On Track to Graduate"),
        "dropout_probability": p_dropout,
        "graduate_probability": p_graduate,
        "risk_level": level,
        "cgpa": cgpa,
        "standing": standing,
        "risk_bands": meta["risk_bands"],
        "model_auc": meta["test_metrics"].get("ROC-AUC"),
    }
    result["drivers"] = explain_record(pipeline, record, stage, p_dropout) if explain else []
    return result


def predict_batch(forms, stage=None):
    """Score a DataFrame of students (form schema). Returns a results frame."""
    forms = forms.reset_index(drop=True)
    out = forms.copy()
    stages = []
    for i, row in forms.iterrows():
        has_s2 = pd.notna(row.get("s2_registered"))
        stages.append(stage or ("later_stage" if has_s2 else "early_warning"))
    out["stage"] = stages
    out["dropout_probability"] = np.nan
    out["risk_level"] = ""
    out["cgpa"] = np.nan
    for st in sorted(set(stages)):
        idx = [i for i, s in enumerate(stages) if s == st]
        pipeline, meta = load_stage(st)
        rec = build_records(forms.loc[idx])
        p = pipeline.predict_proba(rec)[:, 0]
        out.loc[idx, "dropout_probability"] = p
        out.loc[idx, "risk_level"] = [risk_level(x, meta["risk_bands"]) for x in p]
        out.loc[idx, "cgpa"] = rec["cgpa_s2" if st == "later_stage" else "cgpa_s1"].to_numpy()
    return out


if __name__ == "__main__":
    demo = {
        "program_group": "Computer Science", "degree_level": "Undergraduate",
        "current_semester": 2, "age": 20, "hostel_resident": 1, "scholarship": 0,
        "fee_defaulter": 1, "evening_programme": 0, "admission_merit_pct": 68,
        "prior_marks_pct": 66, "mother_edu": 2, "father_edu": 3,
        "s1_registered": 6, "s1_passed": 3, "s1_absent": 1, "s1_gpa": 1.4,
        "s2_registered": 5, "s2_passed": 2, "s2_absent": 2, "s2_gpa": 1.1,
    }
    r = predict_student(demo)
    print({k: v for k, v in r.items() if k != "drivers"})
    for d in r["drivers"]:
        print(f"  {d['factor']:45s} {d['impact']:+.3f}")
