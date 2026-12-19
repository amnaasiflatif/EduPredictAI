"""
EduPredict AI - Model Evaluation Module
=======================================

Creates evaluation figures from the saved test predictions:
ROC curve, precision-recall curve, confusion matrix and calibration curve
for each stage (Portuguese test records = headline, Pakistani shown apart).

Run:  python -m src.evaluate
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay, auc, confusion_matrix, precision_recall_curve, roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import STAGES

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, RED = "#12355B", "#0E9F8E", "#C0392B"


def evaluate_stage(stage):
    path = REPORTS / f"{stage}_test_predictions.csv"
    if not path.exists():
        print(f"  skipped {stage}: run python -m src.train first")
        return
    df = pd.read_csv(path)
    df = df[df["source"] == "Portugal"]
    y = (df["actual"] == 0).astype(int)
    p = df["dropout_probability"]
    pred = (df["predicted"] == 0).astype(int)
    title = STAGES[stage]["title"]

    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, color=TEAL, lw=2.5, label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#9AA5B1")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (dropout caught)",
           title=f"ROC curve - {title}")
    ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(FIGURES / f"{stage}_roc_curve.png", dpi=160); plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rec, prec, color=NAVY, lw=2.5)
    ax.set(xlabel="Recall (dropout caught)", ylabel="Precision",
           title=f"Precision-recall - {title}")
    fig.tight_layout(); fig.savefig(FIGURES / f"{stage}_precision_recall.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y, pred),
                           display_labels=["Graduate", "Dropout"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix - {title}")
    fig.tight_layout(); fig.savefig(FIGURES / f"{stage}_confusion_matrix.png", dpi=160); plt.close(fig)

    frac, mean_p = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(mean_p, frac, "o-", color=RED, lw=2)
    ax.plot([0, 1], [0, 1], "--", color="#9AA5B1")
    ax.set(xlabel="Predicted dropout probability", ylabel="Observed dropout rate",
           title=f"Calibration - {title}")
    fig.tight_layout(); fig.savefig(FIGURES / f"{stage}_calibration.png", dpi=160); plt.close(fig)
    print(f"  {stage}: figures saved")


def main():
    print("EDUPREDICT AI - EVALUATION")
    for stage in STAGES:
        evaluate_stage(stage)
    print("EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
