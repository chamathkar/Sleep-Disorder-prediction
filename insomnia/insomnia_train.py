"""
insomnia_train.py
=================
Trains a Logistic Regression model on EEG spectral features to classify
Insomnia vs Normal sleep using subject-wise Stratified 5-Fold Cross-Validation.

Usage:
    python insomnia/insomnia_train.py
    python insomnia/insomnia_train.py --data_path data/EEG_feature_dataset.csv
    python insomnia/insomnia_train.py --data_path data/EEG_feature_dataset.csv --output_path models/dl_model/insomnia_model.pkl

Dataset:
    EEG_feature_dataset.csv  — 31,281 rows, 26 columns
    Mendeley subset (class_label 0 or 1): 21,162 epochs, 22 subjects
    Features: 18 EEG spectral + Hjorth features

Output:
    models/dl_model/insomnia_model.pkl  — Trained pipeline (StandardScaler + LR)
    results/insomnia_subject_predictions.csv
    results/insomnia_metrics.json
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DEFAULT_CSV_PATH = os.path.join(PROJECT_DIR, "data", "EEG_feature_dataset.csv")
DEFAULT_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "dl_model", "insomnia_model.pkl")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# ---------------------------------------------------------------------------
# EEG feature columns used for classification
# ---------------------------------------------------------------------------
FEATURES = [
    "delta_power",
    "delta_relative",
    "theta_power",
    "theta_relative",
    "alpha_power",
    "alpha_relative",
    "sigma_power",
    "sigma_relative",
    "beta_power",
    "beta_relative",
    "delta_theta_ratio",
    "theta_alpha_ratio",
    "delta_alpha_ratio",
    "theta_beta_ratio",
    "spectral_entropy",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
]


# ---------------------------------------------------------------------------
# Step 1: Load and prepare dataset
# ---------------------------------------------------------------------------
def load_and_prepare_data(csv_path: str):
    """
    Load EEG_feature_dataset.csv, filter to the Mendeley insomnia subset,
    run data quality checks, and return (X, y, groups, insomnia_df).
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] Dataset not found: {csv_path}")
        print("Please place EEG_feature_dataset.csv in the data/ folder.")
        sys.exit(1)

    print("=" * 60)
    print("STEP 1: Loading dataset")
    print("=" * 60)
    df = pd.read_csv(csv_path)
    print(f"Full dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # --- Dataset source distribution ---
    print("\nDataset source distribution:")
    print(df["dataset"].value_counts().to_string())
    print("\nClass label distribution:")
    print(df["class_label"].value_counts().sort_index().to_string())

    # --- Filter to Mendeley insomnia-only subset ---
    print("\n" + "=" * 60)
    print("STEP 2: Creating insomnia-only subset (Mendeley, class 0/1)")
    print("=" * 60)
    insomnia_df = df[
        (df["dataset"] == "Mendeley") & (df["class_label"].isin([0, 1]))
    ].copy()
    insomnia_df.reset_index(drop=True, inplace=True)

    print(f"Total epochs    : {len(insomnia_df)}")
    print(f"Total subjects  : {insomnia_df['subject_id'].nunique()}")
    print("Class distribution:")
    print(
        insomnia_df["class_label"]
        .value_counts()
        .sort_index()
        .rename({0: "Normal", 1: "Insomnia"})
        .to_string()
    )

    # --- Data quality check ---
    print("\n" + "=" * 60)
    print("STEP 3: Data quality check")
    print("=" * 60)
    missing = insomnia_df[FEATURES].isnull().sum().sum()
    infinite = np.isinf(insomnia_df[FEATURES].to_numpy()).sum()
    duplicates = insomnia_df.duplicated().sum()
    print(f"Missing values  : {missing}")
    print(f"Infinite values : {infinite}")
    print(f"Duplicate rows  : {duplicates}")

    subject_labels = insomnia_df.groupby("subject_id")["class_label"].nunique()
    multi_label = (subject_labels > 1).sum()
    print(f"Subjects with multiple labels: {multi_label}")

    if missing > 0 or infinite > 0:
        print("[WARNING] Data quality issues found — imputing with column medians.")
        for col in FEATURES:
            insomnia_df[col] = insomnia_df[col].replace([np.inf, -np.inf], np.nan)
            insomnia_df[col].fillna(insomnia_df[col].median(), inplace=True)

    # --- Prepare X, y, groups ---
    X = insomnia_df[FEATURES].copy()
    y = insomnia_df["class_label"].copy()
    groups = insomnia_df["subject_id"].copy()

    print("\n" + "=" * 60)
    print("STEP 4: Feature / target / groups summary")
    print("=" * 60)
    print(f"X shape         : {X.shape}")
    print(f"y shape         : {y.shape}")
    print(f"Unique subjects : {groups.nunique()}")

    assert len(X) == len(y) == len(groups)
    assert X.columns.tolist() == FEATURES

    return X, y, groups, insomnia_df


# ---------------------------------------------------------------------------
# Step 2: Build subject-level 5-fold splits
# ---------------------------------------------------------------------------
def build_subject_folds(insomnia_df, groups, n_splits=5, random_state=42):
    """
    Create subject-wise Stratified K-Fold splits so that all epochs from
    a given subject appear exclusively in training OR validation.
    """
    subject_summary = (
        insomnia_df.groupby(["subject_id", "class_label"])
        .size()
        .reset_index(name="epoch_count")
        .sort_values(["class_label", "subject_id"])
    )

    subjects = subject_summary[["subject_id", "class_label"]].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    balanced_folds = []
    print("\n" + "=" * 60)
    print(f"STEP 5: Building {n_splits}-fold subject-level splits")
    print("=" * 60)

    for fold, (train_sub_idx, val_sub_idx) in enumerate(
        skf.split(subjects["subject_id"], subjects["class_label"]), start=1
    ):
        train_subjects = set(subjects.iloc[train_sub_idx]["subject_id"])
        val_subjects = set(subjects.iloc[val_sub_idx]["subject_id"])

        train_idx = np.where(groups.isin(train_subjects).to_numpy())[0]
        val_idx = np.where(groups.isin(val_subjects).to_numpy())[0]

        balanced_folds.append((train_idx, val_idx))

        assert train_subjects.isdisjoint(val_subjects), "Subject leakage detected!"
        print(
            f"  Fold {fold}: train_subjects={len(train_subjects)}, "
            f"val_subjects={len(val_subjects)}, "
            f"train_epochs={len(train_idx)}, val_epochs={len(val_idx)}"
        )

    return balanced_folds


# ---------------------------------------------------------------------------
# Step 3: Cross-validation + evaluation
# ---------------------------------------------------------------------------
def run_cross_validation(X, y, groups, balanced_folds):
    """
    Run subject-wise 5-fold cross-validation using Logistic Regression.
    Returns epoch-level OOF predictions and subject-level aggregated results.
    """
    base_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    oof_probabilities = np.zeros(len(X))

    print("\n" + "=" * 60)
    print("STEP 6: Cross-validation training")
    print("=" * 60)

    for fold, (train_idx, val_idx) in enumerate(balanced_folds, start=1):
        model = clone(base_model)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof_probabilities[val_idx] = probs
        print(f"  Fold {fold} complete")

    # Aggregate epoch-level probabilities to subject level
    epoch_df = pd.DataFrame({
        "subject_id": groups.values,
        "actual": y.values,
        "predicted_probability": oof_probabilities,
    })

    subject_predictions = (
        epoch_df.groupby("subject_id")
        .agg(
            actual=("actual", "first"),
            predicted_probability=("predicted_probability", "mean"),
        )
        .reset_index()
    )

    subject_predictions["predicted"] = (
        subject_predictions["predicted_probability"] >= 0.5
    ).astype(int)

    return epoch_df, subject_predictions


# ---------------------------------------------------------------------------
# Step 4: Evaluate and report
# ---------------------------------------------------------------------------
def evaluate(subject_predictions):
    """Print and return evaluation metrics at the subject level."""
    actual = subject_predictions["actual"]
    predicted = subject_predictions["predicted"]
    probabilities = subject_predictions["predicted_probability"]

    metrics = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, zero_division=0),
        "Recall": recall_score(actual, predicted, zero_division=0),
        "F1_Score": f1_score(actual, predicted, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(actual, predicted),
        "ROC_AUC": roc_auc_score(actual, probabilities),
        "PR_AUC": average_precision_score(actual, probabilities),
        "MCC": matthews_corrcoef(actual, predicted),
        "Brier_Score": brier_score_loss(actual, probabilities),
    }

    cm = confusion_matrix(actual, predicted)

    print("\n" + "=" * 60)
    print("STEP 7: Evaluation results (subject level, 22 subjects)")
    print("=" * 60)
    for key, val in metrics.items():
        print(f"  {key:<25}: {val:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            actual, predicted, target_names=["Normal", "Insomnia"], zero_division=0
        )
    )

    return metrics, cm


# ---------------------------------------------------------------------------
# Step 5: Train final model on full dataset and save
# ---------------------------------------------------------------------------
def train_final_model(X, y, groups, model_path: str):
    """Train on ALL data and save the final model."""
    print("\n" + "=" * 60)
    print("STEP 8: Training final model on full dataset")
    print("=" * 60)

    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    final_model.fit(X, y)
    print(f"  Training epochs  : {len(X)}")
    print(f"  Training subjects: {groups.nunique()}")
    print(f"  Features used    : {X.shape[1]}")

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(final_model, model_path)
    print(f"  Model saved to   : {model_path}")

    return final_model


# ---------------------------------------------------------------------------
# Step 6: Save results
# ---------------------------------------------------------------------------
def save_results(subject_predictions, epoch_df, metrics, model_path):
    """Save subject predictions, epoch predictions, and metrics to results/."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    subject_path = os.path.join(RESULTS_DIR, "insomnia_subject_predictions.csv")
    subject_predictions.to_csv(subject_path, index=False)
    print(f"  Saved: {subject_path}")

    epoch_path = os.path.join(RESULTS_DIR, "insomnia_epoch_predictions.csv")
    epoch_df.to_csv(epoch_path, index=False)
    print(f"  Saved: {epoch_path}")

    metrics_path = os.path.join(RESULTS_DIR, "insomnia_metrics.json")
    config = {
        "model": "Logistic Regression",
        "preprocessing": "StandardScaler",
        "max_iter": 2000,
        "class_weight": "balanced",
        "random_state": 42,
        "n_features": len(FEATURES),
        "features": FEATURES,
        "validation": "Subject-wise Stratified 5-Fold CV",
        "classification_threshold": 0.5,
        "metrics": metrics,
        "model_path": model_path,
    }
    with open(metrics_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"  Saved: {metrics_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train Insomnia Detection model from EEG features"
    )
    parser.add_argument(
        "--data_path",
        default=DEFAULT_CSV_PATH,
        help="Path to EEG_feature_dataset.csv",
    )
    parser.add_argument(
        "--output_path",
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained model (.pkl)",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("INSOMNIA DETECTION — TRAINING PIPELINE")
    print("=" * 60)
    print(f"Dataset : {args.data_path}")
    print(f"Output  : {args.output_path}")

    # Run pipeline
    X, y, groups, insomnia_df = load_and_prepare_data(args.data_path)
    balanced_folds = build_subject_folds(insomnia_df, groups)
    epoch_df, subject_predictions = run_cross_validation(X, y, groups, balanced_folds)
    metrics, cm = evaluate(subject_predictions)
    final_model = train_final_model(X, y, groups, args.output_path)
    save_results(subject_predictions, epoch_df, metrics, args.output_path)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
