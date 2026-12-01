"""
insomnia_evaluate.py
====================
Evaluates the trained Insomnia Detection model and generates diagnostic plots:
  - Confusion matrix
  - ROC curve
  - Precision-Recall curve
  - Feature coefficient analysis (bar chart)

Requires insomnia_train.py to have been run first so that:
  - models/dl_model/insomnia_model.pkl  exists
  - results/insomnia_subject_predictions.csv  exists
  - data/EEG_feature_dataset.csv  is accessible (for feature importance)

Usage:
    python insomnia/insomnia_evaluate.py
    python insomnia/insomnia_evaluate.py --predictions results/insomnia_subject_predictions.csv
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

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
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    classification_report,
)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DEFAULT_PREDICTIONS = os.path.join(PROJECT_DIR, "results", "insomnia_subject_predictions.csv")
DEFAULT_MODEL = os.path.join(PROJECT_DIR, "models", "dl_model", "insomnia_model.pkl")
FIGURES_DIR = os.path.join(PROJECT_DIR, "results", "figures", "insomnia")

FEATURES = [
    "delta_power", "delta_relative",
    "theta_power", "theta_relative",
    "alpha_power", "alpha_relative",
    "sigma_power", "sigma_relative",
    "beta_power", "beta_relative",
    "delta_theta_ratio", "theta_alpha_ratio",
    "delta_alpha_ratio", "theta_beta_ratio",
    "spectral_entropy",
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
]


# ---------------------------------------------------------------------------
# 1. Load predictions
# ---------------------------------------------------------------------------
def load_predictions(predictions_path: str) -> pd.DataFrame:
    if not os.path.exists(predictions_path):
        raise FileNotFoundError(
            f"Predictions file not found: {predictions_path}\n"
            "Run insomnia_train.py first."
        )
    df = pd.read_csv(predictions_path)
    print(f"Loaded {len(df)} subject-level predictions from {predictions_path}")
    print(f"Columns: {df.columns.tolist()}")
    return df


# ---------------------------------------------------------------------------
# 2. Print full evaluation metrics
# ---------------------------------------------------------------------------
def print_evaluation_metrics(subject_predictions: pd.DataFrame):
    y_true = subject_predictions["actual"]
    y_pred = subject_predictions["predicted"]
    y_prob = subject_predictions["predicted_probability"]

    print("\n" + "=" * 60)
    print("INSOMNIA MODEL — SUBJECT-LEVEL EVALUATION")
    print("=" * 60)

    print(f"  Accuracy           : {accuracy_score(y_true, y_pred) * 100:.2f}%")
    print(f"  Precision          : {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  Recall             : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  F1 Score           : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  Balanced Accuracy  : {balanced_accuracy_score(y_true, y_pred):.4f}")
    print(f"  ROC-AUC            : {roc_auc_score(y_true, y_prob):.4f}")
    print(f"  PR-AUC             : {average_precision_score(y_true, y_prob):.4f}")
    print(f"  MCC                : {matthews_corrcoef(y_true, y_pred):.4f}")
    print(f"  Brier Score        : {brier_score_loss(y_true, y_prob):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true, y_pred, target_names=["Normal", "Insomnia"], zero_division=0
        )
    )

    # Subject-wise prediction table
    display_df = subject_predictions.copy()
    display_df["actual_label"] = display_df["actual"].map({0: "Normal", 1: "Insomnia"})
    display_df["predicted_label"] = display_df["predicted"].map({0: "Normal", 1: "Insomnia"})
    display_df["result"] = np.where(
        display_df["actual"] == display_df["predicted"], "✓ Correct", "✗ Incorrect"
    )

    print("\nSubject-Level Predictions:")
    print(
        display_df[["subject_id", "actual_label", "predicted_label",
                     "predicted_probability", "result"]].to_string(index=False)
    )


# ---------------------------------------------------------------------------
# 3. Plot confusion matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(subject_predictions: pd.DataFrame, save_dir: str):
    y_true = subject_predictions["actual"]
    y_pred = subject_predictions["predicted"]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Insomnia"])
    disp.plot(cmap="Blues", values_format="d", ax=ax)
    ax.set_title("Insomnia Detection — Confusion Matrix")
    plt.tight_layout()

    path = os.path.join(save_dir, "insomnia_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# 4. Plot ROC curve
# ---------------------------------------------------------------------------
def plot_roc_curve(subject_predictions: pd.DataFrame, save_dir: str):
    y_true = subject_predictions["actual"]
    y_prob = subject_predictions["predicted_probability"]

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Insomnia Detection")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "insomnia_roc_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# 5. Plot Precision-Recall curve
# ---------------------------------------------------------------------------
def plot_pr_curve(subject_predictions: pd.DataFrame, save_dir: str):
    y_true = subject_predictions["actual"]
    y_prob = subject_predictions["predicted_probability"]

    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(
        recall_vals, precision_vals,
        label=f"Logistic Regression (AP = {pr_auc:.4f})",
        linewidth=2,
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Insomnia Detection")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "insomnia_pr_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# 6. Plot feature coefficient analysis (requires loaded model)
# ---------------------------------------------------------------------------
def plot_feature_coefficients(model_path: str, save_dir: str):
    if not os.path.exists(model_path):
        print(f"  [SKIP] Model not found: {model_path}")
        return

    model = joblib.load(model_path)
    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_[0]

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": coefficients,
        "Abs_Importance": np.abs(coefficients),
    }).sort_values("Abs_Importance", ascending=False).reset_index(drop=True)

    print("\nEEG Feature Coefficient Analysis (top 18):")
    print(importance_df.round(4).to_string(index=False))

    colors = ["tomato" if v < 0 else "steelblue" for v in importance_df["Coefficient"]]

    plt.figure(figsize=(10, 8))
    plt.barh(importance_df["Feature"], importance_df["Coefficient"], color=colors)
    plt.axvline(x=0, color="black", linewidth=0.8)
    plt.xlabel("Logistic Regression Coefficient")
    plt.ylabel("EEG Feature")
    plt.title("EEG Feature Importance — Insomnia vs Normal")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    path = os.path.join(save_dir, "insomnia_feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the Insomnia Detection model and generate plots"
    )
    parser.add_argument(
        "--predictions",
        default=DEFAULT_PREDICTIONS,
        help="Path to insomnia_subject_predictions.csv",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Path to insomnia_model.pkl",
    )
    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("INSOMNIA DETECTION — EVALUATION & PLOTS")
    print("=" * 60)

    subject_predictions = load_predictions(args.predictions)
    print_evaluation_metrics(subject_predictions)

    print("\nGenerating plots...")
    plot_confusion_matrix(subject_predictions, FIGURES_DIR)
    plot_roc_curve(subject_predictions, FIGURES_DIR)
    plot_pr_curve(subject_predictions, FIGURES_DIR)
    plot_feature_coefficients(args.model, FIGURES_DIR)

    print(f"\nAll plots saved to: {FIGURES_DIR}")
    print("EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
