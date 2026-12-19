
# ==========================================
# EduPredict AI - Exploratory Data Analysis
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datetime import datetime

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "student_dropout_dataset.csv"

FIGURES_DIR = BASE_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Unique identifier for this analysis run
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# Load dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("EDUPREDICT AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ------------------------------------------
# 1. Target Distribution
# ------------------------------------------

print("\n1. TARGET DISTRIBUTION")

print(df["Target"].value_counts())

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Target",
    order=["Graduate", "Dropout", "Enrolled"]
)

plt.title("Student Outcome Distribution")
plt.xlabel("Student Outcome")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / f"target_distribution_{RUN_ID}.png",
    dpi=300
)
plt.show()

# ------------------------------------------
# 2. Student Age Distribution
# ------------------------------------------

print("\n2. STUDENT AGE STATISTICS")

print(df["Age at enrollment"].describe())

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age at enrollment",
    bins=20,
    kde=True
)

plt.title("Distribution of Student Ages")
plt.xlabel("Age at Enrollment")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / f"student_age_distribution_{RUN_ID}.png",
    dpi=300
)
plt.show()

# ------------------------------------------
# 3. Admission Grade Distribution
# ------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Admission grade",
    bins=25,
    kde=True
)

plt.title("Admission Grade Distribution")
plt.xlabel("Admission Grade")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / f"admission_grade_distribution_{RUN_ID}.png",
    dpi=300
)
plt.show()

# ------------------------------------------
# 4. First Semester Grade Distribution
# ------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Curricular units 1st sem (grade)",
    bins=25,
    kde=True
)

plt.title("First Semester Grade Distribution")
plt.xlabel("First Semester Grade")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / f"first_semester_grade_distribution_{RUN_ID}.png",
    dpi=300
)
plt.show()

# ------------------------------------------
# 5. Academic Performance by Outcome
# ------------------------------------------

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Target",
    y="Curricular units 1st sem (grade)",
    order=["Graduate", "Dropout", "Enrolled"]
)

plt.title("First Semester Grades by Student Outcome")
plt.xlabel("Student Outcome")
plt.ylabel("First Semester Grade")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / f"first_semester_outcome_comparison_{RUN_ID}.png",
    dpi=300
)
plt.show()

# ------------------------------------------
# 6. Correlation Heatmap
# ------------------------------------------

# Only use quantitative measurements here.
# Exclude integer-coded categorical variables.

numeric_features = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",

    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",

    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",

    "Unemployment rate",
    "Inflation rate",
    "GDP"
]

correlation = df[numeric_features].corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Quantitative Features")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / f"correlation_heatmap_{RUN_ID}.png",
    dpi=300
)
plt.show()

# ------------------------------------------
# 7. Average First Semester Performance
# ------------------------------------------

print("\n7. ACADEMIC PERFORMANCE BY OUTCOME")

performance = df.groupby("Target")[
    [
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)"
    ]
].mean().round(2)

print(performance)

# Save summary
performance.to_csv(
    BASE_DIR / "reports" /
    f"academic_performance_summary_{RUN_ID}.csv"
)

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nAll charts saved in:")
print(FIGURES_DIR)
