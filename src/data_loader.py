
# ==========================================
# EduPredict AI - Dataset Downloader
# UCI Dataset ID: 697
# ==========================================

import pandas as pd
from ucimlrepo import fetch_ucirepo
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset storage location
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("EDUPREDICT AI - DATASET DOWNLOAD")
print("=" * 55)

# Download official UCI dataset
print("\nDownloading dataset from UCI...")

dataset = fetch_ucirepo(id=697)

# Extract features and target
X = dataset.data.features
y = dataset.data.targets

# Combine features and target
df = pd.concat([X, y], axis=1)

# Save original dataset
dataset_path = RAW_DIR / "student_dropout_dataset.csv"
df.to_csv(dataset_path, index=False)

# Save variable descriptions
variables_path = RAW_DIR / "dataset_variables.csv"
dataset.variables.to_csv(variables_path, index=False)

print("\nDOWNLOAD SUCCESSFUL!")

print("\nDataset Information")
print("-" * 40)

print("Total student records:", df.shape[0])
print("Total columns:", df.shape[1])
print("Input features:", X.shape[1])
print("Target columns:", y.shape[1])

print("\nColumn Names:")
print(df.columns.tolist())

print("\nTarget Distribution:")
print(y.iloc[:, 0].value_counts())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nFirst 5 Records:")
print(df.head())

print("\nSaved Files:")
print(dataset_path)
print(variables_path)

print("\nDATASET DOWNLOAD AND INSPECTION COMPLETED!")
