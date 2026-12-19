"""
EduPredict AI - Dataset Inspection
==================================
Audits BOTH raw datasets (Portuguese UCI file and Pakistani Excel file) and
prints the quality problems that matter for training.

Run:  python -m src.inspect_data
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_integration import PAKISTAN_PATH, PORTUGAL_PATH


def audit(df, name, target):
    print("\n" + "=" * 64)
    print(name)
    print("=" * 64)
    print("Rows:", len(df), "| Columns:", df.shape[1])
    print("Missing values:", int(df.isna().sum().sum()))
    print("Exact duplicate rows:", int(df.duplicated().sum()))
    print("\nOutcome distribution:")
    print(df[target].value_counts().to_string())


def main():
    pt = pd.read_csv(PORTUGAL_PATH)
    audit(pt, "PORTUGUESE DATASET (UCI id 697)", "Target")

    pk = pd.read_excel(PAKISTAN_PATH)
    audit(pk, "PAKISTANI DATASET (pakistan_candidate.xlsx)", "Status")
    print("Repeated StudentID values:", int(pk["StudentID"].duplicated().sum()))
    print("Malformed Level labels:", int(pk["Level"].astype(str).str.contains(r"\[\]").sum()))
    print("\nMean GPA by outcome (a useful dataset should show a clear gap):")
    print(pk.groupby("Status")["GPA"].mean().round(3).to_string())
    print("\nPhD students aged under 22:", int(((pk["Level"] == "PhD") & (pk["Age"] < 22)).sum()))


if __name__ == "__main__":
    main()
