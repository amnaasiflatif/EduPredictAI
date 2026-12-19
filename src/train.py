"""
EduPredict AI - Model Training Module
=====================================

For each prediction stage (early_warning, later_stage):

 1. Trains on the UNIFIED Portuguese + Pakistani dataset.
 2. Tunes six model families with 5-fold stratified cross-validation:
       Logistic Regression, Decision Tree, Random Forest,
       Gradient Boosting, Support Vector Machine, Stacked Ensemble.
 3. Selects the best model on cross-validated ROC-AUC (never on the test set).
 4. Learns the decision threshold and risk bands from out-of-fold predictions.
 5. Evaluates once on the untouched test set (overall and per data source).
 6. Runs a data-source ablation (Portugal-only vs pooled training).
 7. Saves one self-contained pipeline per stage + metadata + reports.

Run:  python -m src.train          (about 5-10 minutes)
      python -m src.train --fast   (quick smoke test)
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import STAGES, model_input_columns
from src.preprocessing import build_preprocessor, load_splits

warnings.filterwarnings("ignore")

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 5


# ---------------------------------------------------------------------------
# Models and search spaces
# ---------------------------------------------------------------------------
def candidate_models(n_iter):
    """name -> (estimator, param distributions, iterations)"""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
            {
                "model__C": loguniform(1e-2, 1e2),
                "model__class_weight": [None, "balanced"],
            },
            n_iter,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": randint(3, 9),
                "model__min_samples_leaf": randint(5, 60),
                "model__ccp_alpha": loguniform(1e-5, 1e-2),
                "model__class_weight": [None, "balanced"],
            },
            n_iter,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__max_depth": randint(4, 16),
                "model__min_samples_leaf": randint(2, 25),
                "model__max_features": uniform(0.2, 0.6),
                "model__class_weight": [None, "balanced_subsample"],
            },
            max(4, int(n_iter * 0.6)),
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(
                random_state=RANDOM_STATE, early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=20),
            {
                "model__learning_rate": loguniform(0.02, 0.2),
                "model__max_depth": randint(2, 6),
                "model__max_leaf_nodes": randint(6, 32),
                "model__min_samples_leaf": randint(10, 60),
                "model__l2_regularization": loguniform(1e-3, 10),
                "model__max_iter": randint(200, 600),
            },
            n_iter,
        ),
        "Support Vector Machine": (
            SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
            {
                "model__C": loguniform(0.3, 20),
                "model__gamma": loguniform(1e-4, 5e-2),
            },
            max(6, n_iter // 2),
        ),
    }


def signal_auc(estimator, X, y):
    """
    ROC-AUC on the records that carry a learnable signal (Portuguese rows).

    The Pakistani file's outcomes are statistically unrelated to its features
    (see data_source_ablation.csv), so scoring models on it only adds noise
    to model selection.  Pakistani rows are still used for training.
    """
    mask = X["source"].isin(["Portugal", "Local University"]).to_numpy()
    if mask.sum() == 0 or len(np.unique(np.asarray(y)[mask])) < 2:
        mask = np.ones(len(X), dtype=bool)
    p = estimator.predict_proba(X[mask])[:, 0]
    return roc_auc_score(np.asarray(y)[mask] == 0, p)


def with_preprocessing(stage, estimator):
    return Pipeline([
        ("preprocess", build_preprocessor(stage)),
        ("model", estimator),
    ])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def dropout_metrics(y_true, p_dropout, threshold=0.5):
    """All metrics are expressed for the Dropout (Fail) class."""
    y_true = np.asarray(y_true)
    actual_dropout = (y_true == 0).astype(int)
    predicted_dropout = (p_dropout >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(actual_dropout, predicted_dropout),
        "Dropout Precision": precision_score(actual_dropout, predicted_dropout, zero_division=0),
        "Dropout Recall": recall_score(actual_dropout, predicted_dropout, zero_division=0),
        "Dropout F1": f1_score(actual_dropout, predicted_dropout, zero_division=0),
        "ROC-AUC": roc_auc_score(actual_dropout, p_dropout),
        "PR-AUC": average_precision_score(actual_dropout, p_dropout),
        "Brier": brier_score_loss(actual_dropout, p_dropout),
    }


def best_f1_threshold(y_true, p_dropout):
    actual = (np.asarray(y_true) == 0).astype(int)
    precision, recall, thresholds = precision_recall_curve(actual, p_dropout)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    return float(thresholds[int(np.argmax(f1))])


def risk_bands(y_true, p_dropout, decision_threshold):
    """
    Data-driven risk bands from out-of-fold predictions.
      High     : probability at or above the F1-optimal decision threshold
      Low      : below the point where 95 % of real dropouts are already caught
      Moderate : in between
    """
    actual = (np.asarray(y_true) == 0).astype(int)
    order = np.sort(np.unique(np.round(p_dropout, 3)))
    low = 0.25
    for t in order:
        recall = ((p_dropout >= t) & (actual == 1)).sum() / max(actual.sum(), 1)
        if recall < 0.95:
            break
        low = float(t)
    high = float(decision_threshold)
    low = float(np.clip(low, 0.20, 0.40))
    high = float(np.clip(high, low + 0.15, 0.75))
    return {"low_below": round(low, 3), "high_from": round(high, 3)}


# ---------------------------------------------------------------------------
# Training one stage
# ---------------------------------------------------------------------------
def fit_search(stage, name, estimator, space, iterations, X, y, weights, cv):
    pipe = with_preprocessing(stage, estimator)
    search = RandomizedSearchCV(
        pipe, space, n_iter=iterations, scoring=signal_auc, cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1, refit=True, error_score="raise",
    )
    fit_params = {"model__sample_weight": weights} if name != "Support Vector Machine" else {}
    search.fit(X, y, **fit_params)
    return search


def build_stack(stage, tuned):
    """Stacked ensemble of the tuned LR + Gradient Boosting + Random Forest."""
    def core(name):
        return clone(tuned[name].best_estimator_.named_steps["model"])

    stack = StackingClassifier(
        estimators=[
            ("lr", core("Logistic Regression")),
            ("gb", core("Gradient Boosting")),
            ("rf", core("Random Forest")),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=2000),
        stack_method="predict_proba",
        cv=CV_FOLDS,
        n_jobs=1,
    )
    return with_preprocessing(stage, stack)


def train_stage(stage, train_df, test_df, n_iter, source_weight):
    cfg = STAGES[stage]
    print("\n" + "=" * 70)
    print(f"STAGE: {cfg['title']}")
    print("=" * 70)

    columns = model_input_columns(stage)
    raw_columns = [c for c in train_df.columns if c != "target"]
    X_train, y_train = train_df[raw_columns], train_df["target"].to_numpy()
    X_test, y_test = test_df[raw_columns], test_df["target"].to_numpy()

    weights = np.where(train_df["source"] == "Pakistan", source_weight, 1.0)
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    tuned, rows = {}, []
    for name, (estimator, space, iterations) in candidate_models(n_iter).items():
        started = time.time()
        search = fit_search(stage, name, estimator, space, iterations,
                            X_train, y_train, weights, cv)
        tuned[name] = search
        print(f"  {name:24s} CV ROC-AUC {search.best_score_:.4f}  "
              f"({time.time() - started:4.0f}s)")

    # Stacked ensemble (evaluated with the same CV protocol)
    started = time.time()
    stack = build_stack(stage, tuned)
    stack_scores = []
    for fold_train, fold_valid in cv.split(X_train, y_train):
        model = clone(stack)
        model.fit(X_train.iloc[fold_train], y_train[fold_train],
                  model__sample_weight=weights[fold_train])
        stack_scores.append(
            signal_auc(model, X_train.iloc[fold_valid], y_train[fold_valid]))
    print(f"  {'Stacked Ensemble':24s} CV AUC {np.mean(stack_scores):.4f}  "
          f"({time.time() - started:4.0f}s)")

    candidates = {n: s.best_estimator_ for n, s in tuned.items()}
    cv_auc = {n: s.best_score_ for n, s in tuned.items()}
    stack.fit(X_train, y_train, model__sample_weight=weights)
    candidates["Stacked Ensemble"] = stack
    cv_auc["Stacked Ensemble"] = float(np.mean(stack_scores))

    # ------------------------------------------------------------------
    # Selection on cross-validation only
    # ------------------------------------------------------------------
    best_name = max(cv_auc, key=cv_auc.get)
    print(f"\n  Selected model (highest CV ROC-AUC): {best_name}")

    # Out-of-fold probabilities of the selected model -> threshold + risk bands
    oof = np.zeros(len(X_train))
    for fold_train, fold_valid in cv.split(X_train, y_train):
        model = clone(candidates[best_name])
        fit_kw = ({} if best_name == "Support Vector Machine"
                  else {"model__sample_weight": weights[fold_train]})
        model.fit(X_train.iloc[fold_train], y_train[fold_train], **fit_kw)
        oof[fold_valid] = model.predict_proba(X_train.iloc[fold_valid])[:, 0]
    signal = (train_df["source"] == "Portugal").to_numpy()
    threshold = best_f1_threshold(y_train[signal], oof[signal])
    bands = risk_bands(y_train[signal], oof[signal], threshold)
    print(f"  Decision threshold (OOF-optimal F1): {threshold:.3f}   Risk bands: {bands}")

    # ------------------------------------------------------------------
    # Final test evaluation (every model, once)
    # ------------------------------------------------------------------
    comparison = []
    for name, model in candidates.items():
        p_test = model.predict_proba(X_test)[:, 0]
        m = dropout_metrics(y_test, p_test, 0.5)
        comparison.append({
            "Stage": stage, "Model": name,
            "CV ROC-AUC (signal rows)": cv_auc[name],
            **{f"Test {k}": v for k, v in m.items()},
            "Selected": name == best_name,
        })
    comparison_df = pd.DataFrame(comparison).sort_values("CV ROC-AUC (signal rows)", ascending=False)
    comparison_df.to_csv(REPORTS_DIR / f"{stage}_model_comparison.csv", index=False)

    final = candidates[best_name]
    p_test = final.predict_proba(X_test)[:, 0]
    pooled = dropout_metrics(y_test, p_test, threshold)
    # Headline metrics use the records that carry a learnable signal.
    signal_mask = (test_df["source"] == "Portugal").to_numpy()
    overall = dropout_metrics(y_test[signal_mask], p_test[signal_mask], threshold)

    per_source = {}
    for source in ["Portugal", "Pakistan"]:
        mask = (test_df["source"] == source).to_numpy()
        if mask.sum() > 20 and len(np.unique(y_test[mask])) == 2:
            per_source[source] = dropout_metrics(y_test[mask], p_test[mask], threshold)
            per_source[source]["Records"] = int(mask.sum())

    print("\n  TEST SET (untouched) - headline = Portuguese test records:")
    for k, v in overall.items():
        print(f"    {k:18s}{v:.4f}")
    for source, m in per_source.items():
        print(f"    [{source}] n={m['Records']}  ROC-AUC {m['ROC-AUC']:.4f}  "
              f"Accuracy {m['Accuracy']:.4f}")

    pd.DataFrame({
        "source": test_df["source"].to_numpy(),
        "actual": y_test,
        "dropout_probability": p_test,
        "predicted": np.where(p_test >= threshold, 0, 1),
    }).to_csv(REPORTS_DIR / f"{stage}_test_predictions.csv", index=False)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    joblib.dump(final, MODELS_DIR / f"{stage}_pipeline.joblib")
    metadata = {
        "stage": stage,
        "title": cfg["title"],
        "selected_model": best_name,
        "cv_roc_auc": {k: round(float(v), 4) for k, v in cv_auc.items()},
        "cv_metric": "ROC-AUC on Portuguese records (Pakistani rows carry no learnable signal)",
        "decision_threshold": round(threshold, 4),
        "risk_bands": bands,
        "test_metrics": {k: round(float(v), 4) for k, v in overall.items()},
        "test_metrics_pooled_all_records": {k: round(float(v), 4) for k, v in pooled.items()},
        "test_metrics_by_source": {
            s: {k: round(float(v), 4) for k, v in m.items()}
            for s, m in per_source.items()
        },
        "training_records": int(len(train_df)),
        "training_by_source": train_df["source"].value_counts().to_dict(),
        "pakistan_sample_weight": source_weight,
        "input_columns": columns,
        "best_params": {
            n: {k.replace("model__", ""): (float(v) if isinstance(v, (np.floating, float)) else v)
                for k, v in s.best_params_.items()}
            for n, s in tuned.items()
        },
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "sklearn_version": sklearn.__version__,
    }
    (MODELS_DIR / f"{stage}_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str))
    print(f"\n  Saved {stage}_pipeline.joblib and {stage}_metadata.json")
    return metadata


# ---------------------------------------------------------------------------
# Data-source ablation: does the Pakistani dataset help?
# ---------------------------------------------------------------------------
def source_ablation(train_df, test_df, only_stage=None):
    """
    5-fold cross-validation over ALL records.  Each fold is scored on its
    held-out Portuguese rows (and, separately, its held-out Pakistani rows)
    while the Pakistani training rows get weight 0, 0.25, 0.5 or 1.0.
    A Pakistan-only model shows whether that file carries any signal at all.
    """
    print("\n" + "=" * 70)
    print("DATA-SOURCE ABLATION (5-fold cross-validation)")
    print("=" * 70)
    full = pd.concat([train_df, test_df], ignore_index=True)
    columns = [c for c in full.columns if c != "target"]
    strat = full["source"] + full["target"].astype(str)
    skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "Logistic Regression": LogisticRegression(C=0.5, max_iter=5000),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=250, random_state=RANDOM_STATE),
    }
    rows = []
    for stage in ([only_stage] if only_stage else list(STAGES)):
        for model_name, est in models.items():
            for weight in (0.0, 0.25, 0.5, 1.0):
                pt_auc, pk_auc = [], []
                for a, b in skf.split(full, strat):
                    tr, te = full.iloc[a], full.iloc[b]
                    w = np.where(tr["source"] == "Pakistan", weight, 1.0)
                    keep = w > 0
                    pipe = with_preprocessing(stage, clone(est))
                    pipe.fit(tr[keep][columns], tr[keep]["target"],
                             model__sample_weight=w[keep])
                    for source, bucket in (("Portugal", pt_auc), ("Pakistan", pk_auc)):
                        t = te[te["source"] == source]
                        p = pipe.predict_proba(t[columns])[:, 0]
                        bucket.append(roc_auc_score(t["target"] == 0, p))
                rows.append({
                    "Stage": stage, "Model": model_name,
                    "Training data": f"Portugal + Pakistan (Pakistan weight {weight})"
                                     if weight else "Portugal only",
                    "Portugal CV ROC-AUC": np.mean(pt_auc),
                    "Pakistan CV ROC-AUC": np.mean(pk_auc) if weight else np.nan,
                })
            # Pakistan-only learnability check (train and test inside Pakistan)
            pk = full[full["source"] == "Pakistan"].reset_index(drop=True)
            aucs = []
            for a, b in StratifiedKFold(CV_FOLDS, shuffle=True,
                                        random_state=RANDOM_STATE).split(pk, pk["target"]):
                pipe = with_preprocessing(stage, clone(est))
                pipe.fit(pk.iloc[a][columns], pk.iloc[a]["target"])
                aucs.append(roc_auc_score(
                    pk.iloc[b]["target"] == 0,
                    pipe.predict_proba(pk.iloc[b][columns])[:, 0]))
            rows.append({
                "Stage": stage, "Model": model_name,
                "Training data": "Pakistan only",
                "Portugal CV ROC-AUC": np.nan,
                "Pakistan CV ROC-AUC": np.mean(aucs),
            })
    df = pd.DataFrame(rows)
    path = REPORTS_DIR / "data_source_ablation.csv"
    if only_stage and path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old["Stage"] != only_stage], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(df.round(4).to_string(index=False))
    return df


def write_summary():
    rows = []
    for stage in STAGES:
        path = MODELS_DIR / f"{stage}_metadata.json"
        if path.exists():
            meta = json.loads(path.read_text())
            rows.append({"Stage": stage, "Selected Model": meta["selected_model"],
                         **meta["test_metrics"]})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(REPORTS_DIR / "final_evaluation_comparison.csv", index=False)
        print(df.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="few search iterations")
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--pakistan-weight", type=float, default=0.25,
                        help="sample weight of Pakistani rows in the final fit")
    parser.add_argument("--stage", choices=list(STAGES), help="train one stage only")
    parser.add_argument("--ablation-only", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()
    n_iter = 4 if args.fast else args.iterations

    print("=" * 70)
    print("EDUPREDICT AI - MODEL TRAINING (Portuguese + Pakistani data)")
    print("=" * 70)

    train_df, test_df = load_splits()
    print(f"Training records: {len(train_df):,}  "
          f"{train_df['source'].value_counts().to_dict()}")
    print(f"Testing records : {len(test_df):,}  "
          f"{test_df['source'].value_counts().to_dict()}")

    if args.ablation_only:
        source_ablation(train_df, test_df, args.stage)
        return

    for stage in ([args.stage] if args.stage else list(STAGES)):
        train_stage(stage, train_df, test_df, n_iter, args.pakistan_weight)

    write_summary()
    if not args.stage and not args.skip_ablation:
        source_ablation(train_df, test_df)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
