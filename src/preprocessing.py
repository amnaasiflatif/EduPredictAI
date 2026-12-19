"""
EduPredict AI - Data Preprocessing Module
=========================================

1. Integrates the Portuguese (UCI) and Pakistani datasets into one table.
2. Cleans and audits the data (duplicates, dirty labels, missing values).
3. Creates a stratified train / test split (stratified by source AND outcome,
   so both datasets are represented in every split).
4. Provides the sklearn preprocessing pipeline used by training and prediction.

Run:  python -m src.preprocessing
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_integration import build_unified
from src.feature_engineering import (
    STAGES,
    add_engineered_features,
    feature_lists,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

UNIFIED_PATH = PROCESSED_DIR / "unified_dataset.csv"
TRAIN_PATH = PROCESSED_DIR / "unified_train.csv"
TEST_PATH = PROCESSED_DIR / "unified_test.csv"
QUALITY_PATH = PROCESSED_DIR / "data_quality_report.json"


def build_preprocessor(stage):
    """
    Feature engineering + imputation + scaling + one-hot encoding.

    * Median imputation with missing-value indicators: Pakistani records have
      no semester-level data, and the indicator columns let the model know
      that a value was absent instead of silently treating it as typical.
    """
    numeric, categorical = feature_lists(stage)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    columns = ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("features", FunctionTransformer(
            add_engineered_features, kw_args={"stage": stage}, validate=False)),
        ("columns", columns),
    ])


def load_splits():
    """Return the saved (train_df, test_df)."""
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            "Training data not found. Run:  python -m src.preprocessing"
        )
    return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)


def main():
    print("=" * 66)
    print("EDUPREDICT AI - DATA INTEGRATION AND PREPROCESSING")
    print("=" * 66)

    df, pk_quality = build_unified()

    print("\nUNIFIED DATASET (final outcomes only)")
    summary = (
        df.groupby("source")["target"]
        .agg(records="count", graduated_rate="mean")
        .round(3)
    )
    print(summary.to_string())
    print(f"Total records: {len(df):,}")

    print("\nPAKISTANI DATA QUALITY")
    for key, value in pk_quality.items():
        print(f"  {key}: {value}")

    stratify = df["source"] + "_" + df["target"].astype(str)
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
    )

    df.to_csv(UNIFIED_PATH, index=False)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    report = {
        "pakistan_cleaning": pk_quality,
        "records_by_source": df["source"].value_counts().to_dict(),
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "train_by_source": train_df["source"].value_counts().to_dict(),
        "test_by_source": test_df["source"].value_counts().to_dict(),
        "graduated_rate_by_source": df.groupby("source")["target"].mean().round(4).to_dict(),
        "stages": {name: cfg["title"] for name, cfg in STAGES.items()},
    }
    QUALITY_PATH.write_text(json.dumps(report, indent=2))

    print(f"\nTrain records: {len(train_df):,}   Test records: {len(test_df):,}")
    for stage in STAGES:
        pre = build_preprocessor(stage)
        out = pre.fit_transform(train_df)
        print(f"{stage:14s} -> {out.shape[1]} model features")

    print("\nSaved:", UNIFIED_PATH.name, TRAIN_PATH.name, TEST_PATH.name, QUALITY_PATH.name)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
