"""
EduPredict AI - Data Integration Module
=======================================

Builds ONE unified, cleaned training table from the two raw sources:

    1. Portuguese dataset  (UCI id 697, data/raw/student_dropout_dataset.csv)
    2. Pakistani dataset   (data/raw/pakistan_candidate.xlsx)

Every record is expressed in Pakistani university vocabulary and on the
Pakistani 4.0 GPA scale, so that the application, the models and the
dashboards all speak the same language.

Target (both sources):  1 = Graduated (Pass),  0 = Dropped Out (Fail).
Students who are still "Enrolled" have no final outcome and are excluded
from supervised training.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PORTUGAL_PATH = RAW_DIR / "student_dropout_dataset.csv"
PAKISTAN_PATH = RAW_DIR / "pakistan_candidate.xlsx"

# ---------------------------------------------------------------------------
# Grade conversion (Portuguese 0-20  <->  Pakistani 4.0 GPA)
# ---------------------------------------------------------------------------
# Anchors are aligned on the PASS threshold: a Portuguese 10/20 is the minimum
# pass and corresponds to a Pakistani "D" (GPA 1.0).  0 stays 0 (all failed).
GPA_ANCHORS = np.array([0.0, 1.0, 2.0, 3.0, 3.67, 4.0])
PT_GRADE_ANCHORS = np.array([0.0, 10.0, 12.0, 14.5, 16.5, 18.0])


def pt_grade_to_gpa(grade):
    """Portuguese 0-20 average -> Pakistani 4.0 GPA (piece-wise linear)."""
    return np.interp(grade, PT_GRADE_ANCHORS, GPA_ANCHORS)


def gpa_to_pt_grade(gpa):
    """Pakistani 4.0 GPA -> Portuguese 0-20 average (inverse mapping)."""
    return np.interp(gpa, GPA_ANCHORS, PT_GRADE_ANCHORS)


# Portuguese degree programmes -> the 10 programme groups used in Pakistan.
PT_COURSE_TO_GROUP = {
    33: "Engineering",
    171: "Arts",
    8014: "Social Sciences",
    9003: "Natural Sciences",
    9070: "Arts",
    9085: "Medicine",
    9119: "Computer Science",
    9130: "Natural Sciences",
    9147: "Business Administration",
    9238: "Social Sciences",
    9254: "Business Administration",
    9500: "Medicine",
    9556: "Medicine",
    9670: "Business Administration",
    9773: "Social Sciences",
    9853: "Education",
    9991: "Business Administration",
}

PROGRAM_GROUPS = [
    "Arts", "Business Administration", "Computer Science", "Economics",
    "Education", "Engineering", "Law", "Medicine", "Natural Sciences",
    "Social Sciences",
]

# ---------------------------------------------------------------------------
# Unified schema
# ---------------------------------------------------------------------------
# Columns present in BOTH sources.
SHARED_NUMERIC = ["age", "scholarship", "hostel_resident"]
SHARED_CATEGORICAL = ["program_group"]

# Columns that only the Portuguese records carry (NaN for Pakistani rows).
PT_ONLY_NUMERIC = [
    "admission_merit_pct", "prior_marks_pct", "fee_defaulter",
    "evening_programme", "mother_edu", "father_edu",
]

# Per-semester academic record (Portuguese records only).
SEMESTER_COLS = [
    "courses_registered", "courses_passed", "courses_absent",
    "semester_gpa", "pass_rate", "absent_rate", "failed_courses",
]

# Parents' schooling, converted to the levels Pakistani universities record:
# 0 none, 1 primary/middle, 2 matric, 3 intermediate, 4 bachelor's, 5 master's/PhD
PT_PARENT_EDU = {
    35: 0, 36: 0, 37: 1, 38: 1, 26: 1, 30: 1, 29: 1, 11: 1,
    19: 2, 14: 2, 10: 2, 9: 2, 12: 2, 18: 2, 22: 2, 31: 2, 33: 2,
    1: 3, 13: 3, 20: 3, 25: 3, 27: 3, 39: 3, 42: 3,
    6: 3, 40: 4, 41: 4, 2: 4, 3: 4, 43: 5, 4: 5, 5: 5, 44: 5,
}


def semester_columns(n):
    return [f"sem{n}_{c}" for c in SEMESTER_COLS]


def _safe_ratio(num, den):
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_portugal():
    raw = pd.read_csv(PORTUGAL_PATH)
    out = pd.DataFrame(index=raw.index)
    out["source"] = "Portugal"
    out["age"] = raw["Age at enrollment"].astype(float)
    out["scholarship"] = raw["Scholarship holder"].astype(float)
    out["hostel_resident"] = raw["Displaced"].astype(float)
    out["program_group"] = raw["Course"].map(PT_COURSE_TO_GROUP)
    out["degree_level"] = "Undergraduate"
    out["admission_merit_pct"] = raw["Admission grade"] / 2.0
    out["prior_marks_pct"] = raw["Previous qualification (grade)"] / 2.0
    out["fee_defaulter"] = (
        (raw["Debtor"] == 1) | (raw["Tuition fees up to date"] == 0)
    ).astype(float)
    out["evening_programme"] = (raw["Daytime/evening attendance"] == 0).astype(float)
    out["mother_edu"] = raw["Mother's qualification"].map(PT_PARENT_EDU)
    out["father_edu"] = raw["Father's qualification"].map(PT_PARENT_EDU)

    for n, tag in ((1, "1st"), (2, "2nd")):
        enrolled = raw[f"Curricular units {tag} sem (enrolled)"].astype(float)
        approved = raw[f"Curricular units {tag} sem (approved)"].astype(float)
        absent = raw[f"Curricular units {tag} sem (without evaluations)"].astype(float)
        out[f"sem{n}_courses_registered"] = enrolled
        out[f"sem{n}_courses_passed"] = approved
        out[f"sem{n}_courses_absent"] = absent
        out[f"sem{n}_semester_gpa"] = pt_grade_to_gpa(
            raw[f"Curricular units {tag} sem (grade)"].astype(float)
        )
        out[f"sem{n}_pass_rate"] = _safe_ratio(approved, enrolled)
        out[f"sem{n}_absent_rate"] = _safe_ratio(absent, enrolled)
        out[f"sem{n}_failed_courses"] = (enrolled - approved).clip(lower=0)

    # GPA known after semester 1, and cumulative GPA known after semester 2.
    out["cgpa_s1"] = out["sem1_semester_gpa"]
    out["cgpa_s2"] = _cumulative_gpa(out)
    out["target_label"] = raw["Target"].map(
        {"Graduate": "Graduated", "Dropout": "Dropped Out", "Enrolled": "Enrolled"}
    )
    return out


def _cumulative_gpa(df):
    """Course-weighted cumulative GPA over the semesters that have data."""
    w1 = df["sem1_courses_registered"].clip(lower=0)
    w2 = df["sem2_courses_registered"].clip(lower=0)
    total = w1 + w2
    cg = (df["sem1_semester_gpa"] * w1 + df["sem2_semester_gpa"] * w2)
    return np.where(total > 0, cg / total.replace(0, np.nan), 0.0)


def load_pakistan():
    raw = pd.read_excel(PAKISTAN_PATH)
    quality = {"raw_rows": len(raw)}

    # --- cleaning ---------------------------------------------------------
    dirty = raw["Level"].astype(str).str.contains(r"\[\]", regex=True)
    quality["dirty_labels_fixed"] = int(dirty.sum())
    raw["Level"] = raw["Level"].astype(str).str.replace(r"\[\]", "", regex=True).str.strip()
    quality["duplicate_student_ids"] = int(raw["StudentID"].duplicated().sum())
    before = len(raw)
    raw = raw.drop_duplicates(subset=[c for c in raw.columns if c != "StudentID"])
    quality["exact_duplicate_rows_removed"] = before - len(raw)
    raw = raw[(raw["GPA"].between(0, 4)) & (raw["Age"].between(16, 60))]

    out = pd.DataFrame(index=raw.index)
    out["source"] = "Pakistan"
    out["age"] = raw["Age"].astype(float)
    out["scholarship"] = (raw["Scholarship"] == "Yes").astype(float)
    out["hostel_resident"] = (raw["Hostel"] == "Yes").astype(float)
    out["program_group"] = raw["Program"].where(raw["Program"].isin(PROGRAM_GROUPS))
    out["degree_level"] = raw["Level"]
    # The Pakistani file holds one GPA per student; it is used at both stages.
    out["cgpa_s1"] = raw["GPA"].astype(float)
    out["cgpa_s2"] = raw["GPA"].astype(float)
    out["institution_sector"] = raw["FundingType"]
    out["university"] = raw["University"]
    out["city"] = raw["City"]
    out["extracurricular"] = (raw["Extracurricular"] == "Yes").astype(float)
    out["admission_year"] = raw["Year"]
    out["target_label"] = raw["Status"].map(
        {"Graduated": "Graduated", "Dropped": "Dropped Out", "Enrolled": "Enrolled"}
    )
    quality["clean_rows"] = len(out)
    return out, quality


LOCAL_PATH = RAW_DIR / "university_records.csv"


def load_local_records():
    """
    OPTIONAL: your own university's real historical records.

    Put a CSV at data/raw/university_records.csv using the batch-upload
    template columns (see the app's Batch Assessment page) plus an
    ``outcome`` column with the values  Graduated / Dropped Out / Enrolled.
    They are added to the training data as source "Local University".
    """
    if not LOCAL_PATH.exists():
        return None
    from src.predict import build_records      # imported lazily (avoids a cycle)

    raw = pd.read_csv(LOCAL_PATH)
    if "outcome" not in raw.columns:
        raise ValueError("university_records.csv needs an 'outcome' column.")
    out = build_records(raw)
    out["source"] = "Local University"
    out["target_label"] = raw["outcome"].astype(str).str.strip()
    return out


def build_unified(final_outcomes_only=True):
    """Return (unified_dataframe, pakistan_quality_report)."""
    pt = load_portugal()
    pk, quality = load_pakistan()
    frames = [pt, pk]
    local = load_local_records()
    if local is not None:
        frames.append(local)
        quality["local_university_records"] = int(len(local))
    df = pd.concat(frames, ignore_index=True, sort=False)
    if final_outcomes_only:
        df = df[df["target_label"].isin(["Graduated", "Dropped Out"])].copy()
    df["target"] = (df["target_label"] == "Graduated").astype(int)
    return df.reset_index(drop=True), quality


if __name__ == "__main__":
    data, q = build_unified()
    print(data.groupby("source")["target"].agg(["count", "mean"]))
    print(q)
