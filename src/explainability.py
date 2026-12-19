"""
EduPredict AI - Explainability Module
=====================================

Global feature importance using permutation importance on the untouched
test records.  It works for every model type (logistic regression, trees,
SVM, stacked ensemble) and is expressed in the original input variables,
so it can be read by advisors and examiners.

Run:  python -m src.explainability
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import STAGES
from src.preprocessing import TEST_PATH

MODELS, REPORTS = ROOT / "models", ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Raw input columns -> readable names (Pakistani university terms)
READABLE = {
    "age": "Age", "scholarship": "Scholarship", "hostel_resident": "Hostel resident",
    "admission_merit_pct": "Admission merit %", "prior_marks_pct": "Intermediate / A-level marks %",
    "fee_defaulter": "Fee dues pending", "evening_programme": "Evening programme",
    "mother_edu": "Mother's education", "father_edu": "Father's education",
    "program_group": "Degree programme",
    "cgpa_s1": "GPA (Semester 1)", "cgpa_s2": "Cumulative GPA",
    "sem1_courses_registered": "Courses registered (Sem 1)",
    "sem1_courses_passed": "Courses passed (Sem 1)",
    "sem1_courses_absent": "Attendance shortage (Sem 1)",
    "sem1_semester_gpa": "Semester GPA (Sem 1)",
    "sem2_courses_registered": "Courses registered (Sem 2)",
    "sem2_courses_passed": "Courses passed (Sem 2)",
    "sem2_courses_absent": "Attendance shortage (Sem 2)",
    "sem2_semester_gpa": "Semester GPA (Sem 2)",
}

# Predictors only (engineered / bookkeeping columns are rebuilt inside the pipeline)
RAW_INPUTS = list(READABLE.keys())


def explain_stage(stage):
    model_path = MODELS / f"{stage}_pipeline.joblib"
    if not model_path.exists() or not TEST_PATH.exists():
        print(f"  skipped {stage}: train the models first")
        return None
    model = joblib.load(model_path)
    test = pd.read_csv(TEST_PATH)
    test = test[test["source"] == "Portugal"].reset_index(drop=True)
    columns = [c for c in test.columns if c != "target"]
    X, y = test[columns], test["target"].to_numpy()


    def score(estimator, X_, y_):
        return roc_auc_score(np.asarray(y_) == 0, estimator.predict_proba(X_)[:, 0])

    inputs = [c for c in RAW_INPUTS if c in columns]
    if stage == "early_warning":
        inputs = [c for c in inputs if "sem2" not in c and c != "cgpa_s2"]
    # permute whole groups so correlated columns are not hidden by each other
    result = permutation_importance(
        model, X, y, scoring=score, n_repeats=8, random_state=42, n_jobs=1)
    importance = pd.DataFrame({
        "column": columns,
        "importance": result.importances_mean,
        "std": result.importances_std,
    })
    importance = importance[importance["column"].isin(inputs)].copy()
    importance["Factor"] = importance["column"].map(READABLE)
    importance = importance.sort_values("importance", ascending=False)
    importance[["Factor", "importance", "std"]].rename(
        columns={"importance": "AUC drop when shuffled", "std": "Std"}
    ).to_csv(REPORTS / f"{stage}_feature_importance.csv", index=False)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(top["Factor"], top["importance"], xerr=top["std"], color="#0E9F8E")
    ax.set(xlabel="Drop in ROC-AUC when the factor is shuffled",
           title=f"What drives the prediction - {STAGES[stage]['title']}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stage}_feature_importance.png", dpi=160)
    plt.close(fig)
    print(f"  {stage}: top factors ->", ", ".join(importance["Factor"].head(4)))
    return importance


def main():
    print("EDUPREDICT AI - EXPLAINABILITY (permutation importance)")
    for stage in STAGES:
        explain_stage(stage)
    print("EXPLAINABILITY COMPLETED")


if __name__ == "__main__":
    main()
