"""
apnea_evaluate.py
=================
Evaluates a trained Apnea-ECG CNN model on the validation fold and
generates comprehensive diagnostic plots:
  - Confusion matrix
  - Threshold comparison table (sensitivity vs specificity at 0.30–0.80)
  - Per-recording accuracy breakdown
  - Probability distribution by class
  - ROC-AUC per recording
  - Training history (loss/accuracy curves)

Requires:
  - data/apnea_ecg_processed.npz      (from apnea_preprocess.py)
  - models/dl_model/best_clean_apnea_cnn_fold_2.keras  (from apnea_train.py)
  - TensorFlow ≥ 2.x

Usage:
    python apnea/apnea_evaluate.py
    python apnea/apnea_evaluate.py --model models/dl_model/best_clean_apnea_cnn_fold_2.keras
    python apnea/apnea_evaluate.py --model <path> --fold 1
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DEFAULT_DATA_PATH = os.path.join(PROJECT_DIR, "data", "apnea_ecg_processed.npz")
DEFAULT_MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "dl_model", "best_clean_apnea_cnn_fold_2.keras"
)
FIGURES_DIR = os.path.join(PROJECT_DIR, "results", "figures", "apnea")

FS = 100
SEGMENT_LENGTH = 60 * FS       # 6000 samples


# ---------------------------------------------------------------------------
# Utility: Per-segment Z-score normalization
# ---------------------------------------------------------------------------
def normalize_segments(data: np.ndarray) -> np.ndarray:
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    return ((data - mean) / np.maximum(std, 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Load preprocessed data and isolate the validation fold
# ---------------------------------------------------------------------------
def load_validation_fold(data_path: str, fold_number: int = 2, n_splits: int = 5):
    """
    Reconstruct the same CV split used in training and return the validation
    fold's data alongside the original groups array.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Preprocessed data not found: {data_path}\n"
            "Run apnea_preprocess.py first."
        )

    data = np.load(data_path)
    X = data["X"]
    y = data["y"]
    groups = data["groups"]

    # Merge c05/c06 exactly as done in training
    groups_for_cv = groups.astype(str).copy()
    groups_for_cv[np.isin(groups_for_cv, ["c05", "c06"])] = "c05_c06"

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_folds = list(sgkf.split(X, y, groups_for_cv))

    if fold_number < 1 or fold_number > len(cv_folds):
        raise ValueError(f"fold_number must be 1–{len(cv_folds)}")

    _, val_idx = cv_folds[fold_number - 1]

    X_val = normalize_segments(X[val_idx])
    X_val_cnn = X_val[..., np.newaxis]  # (N, 6000, 1)
    y_val = y[val_idx]
    val_groups = groups[val_idx]        # original recording IDs (not merged)

    print("=" * 60)
    print(f"VALIDATION FOLD {fold_number} LOADED")
    print("=" * 60)
    print(f"Segments       : {len(y_val)}")
    print(f"Normal (0)     : {np.sum(y_val == 0)}")
    print(f"Apnea  (1)     : {np.sum(y_val == 1)}")
    print(f"Recordings     : {sorted(np.unique(val_groups).tolist())}")

    return X_val_cnn, y_val, val_groups


# ---------------------------------------------------------------------------
# 2. Load model and generate predictions
# ---------------------------------------------------------------------------
def predict(model_path: str, X_val_cnn: np.ndarray) -> np.ndarray:
    """Load the saved Keras model and return apnea probability per segment."""
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        print(f"\nModel loaded: {model_path}")
        y_prob = model.predict(X_val_cnn, verbose=0).ravel()
        return y_prob
    except ImportError:
        raise ImportError(
            "TensorFlow is required for evaluation.\n"
            "Run: uv run --python 3.11 --with tensorflow python apnea/apnea_evaluate.py"
        )


# ---------------------------------------------------------------------------
# 3. Full evaluation report
# ---------------------------------------------------------------------------
def print_evaluation_report(y_val: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5):
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_prob)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    print("\n" + "=" * 60)
    print(f"EVALUATION REPORT (threshold={threshold})")
    print("=" * 60)
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  ROC-AUC         : {auc:.4f}")
    print(f"  Sensitivity     : {sensitivity:.4f}  (Apnea recall)")
    print(f"  Specificity     : {specificity:.4f}  (Normal recall)")
    print(f"  F1 Score        : {f1_score(y_val, y_pred, zero_division=0):.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_val, y_pred, target_names=["Normal", "Apnea"], zero_division=0
        )
    )
    print("Confusion Matrix:")
    print(cm)

    return y_pred


# ---------------------------------------------------------------------------
# 4. Threshold comparison analysis
# ---------------------------------------------------------------------------
def threshold_analysis(y_val: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Compare sensitivity, specificity, and F1 across classification thresholds."""
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    results = []

    for thresh in thresholds:
        pred = (y_prob >= thresh).astype(int)
        cm = confusion_matrix(y_val, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) else 0
        specificity = tn / (tn + fp) if (tn + fp) else 0

        results.append({
            "Threshold": thresh,
            "Accuracy": accuracy_score(y_val, pred),
            "Apnea_Precision": precision_score(y_val, pred, zero_division=0),
            "Apnea_Sensitivity": sensitivity,
            "Normal_Specificity": specificity,
            "F1_Score": f1_score(y_val, pred, zero_division=0),
            "Balanced_Accuracy": (sensitivity + specificity) / 2,
        })

    df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("THRESHOLD COMPARISON")
    print("=" * 60)
    print(df.round(4).to_string(index=False))

    best = df.loc[df["Balanced_Accuracy"].idxmax()]
    print(f"\nBest threshold (balanced accuracy): {best['Threshold']}")
    print(best.round(4).to_string())

    return df


# ---------------------------------------------------------------------------
# 5. Per-recording breakdown
# ---------------------------------------------------------------------------
def per_recording_evaluation(
    y_val: np.ndarray,
    y_prob: np.ndarray,
    val_groups: np.ndarray,
    thresholds=(0.50, 0.75),
) -> pd.DataFrame:
    """Evaluate CNN performance for each validation recording separately."""
    rows = []

    for recording in sorted(np.unique(val_groups)):
        mask = val_groups == recording
        actual = y_val[mask]
        probs = y_prob[mask]

        for thresh in thresholds:
            predicted = (probs >= thresh).astype(int)
            normal_count = np.sum(actual == 0)
            apnea_count = np.sum(actual == 1)
            tn = np.sum((actual == 0) & (predicted == 0))
            fp = np.sum((actual == 0) & (predicted == 1))
            fn = np.sum((actual == 1) & (predicted == 0))
            tp = np.sum((actual == 1) & (predicted == 1))

            rows.append({
                "Recording": recording,
                "Threshold": thresh,
                "Segments": len(actual),
                "Normal": normal_count,
                "Apnea": apnea_count,
                "Accuracy": accuracy_score(actual, predicted),
                "Apnea_Precision": precision_score(actual, predicted, zero_division=0),
                "Apnea_Sensitivity": tp / apnea_count if apnea_count else np.nan,
                "Normal_Specificity": tn / normal_count if normal_count else np.nan,
                "F1_Score": f1_score(actual, predicted, zero_division=0),
            })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print("PER-RECORDING EVALUATION")
    print("=" * 60)
    print(df.round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 6. ROC-AUC per recording
# ---------------------------------------------------------------------------
def per_recording_auc(
    y_val: np.ndarray, y_prob: np.ndarray, val_groups: np.ndarray
) -> pd.DataFrame:
    rows = []
    for recording in sorted(np.unique(val_groups)):
        mask = val_groups == recording
        actual = y_val[mask]
        probs = y_prob[mask]
        auc = roc_auc_score(actual, probs) if len(np.unique(actual)) >= 2 else np.nan
        rows.append({
            "Recording": recording,
            "Total_Segments": len(actual),
            "Normal_Segments": int(np.sum(actual == 0)),
            "Apnea_Segments": int(np.sum(actual == 1)),
            "ROC_AUC": auc,
        })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print("ROC-AUC BY RECORDING")
    print("=" * 60)
    print(df.round(4).to_string(index=False))
    overall = roc_auc_score(y_val, y_prob)
    mean_per_rec = df["ROC_AUC"].mean()
    print(f"\n  Overall ROC-AUC      : {overall:.4f}")
    print(f"  Mean per-recording   : {mean_per_rec:.4f}")
    return df


# ---------------------------------------------------------------------------
# 7. Plots
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_val, y_pred, save_dir):
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Apnea"]).plot(
        cmap="Blues", values_format="d", ax=ax
    )
    ax.set_title("Apnea Detection — Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(save_dir, "apnea_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_threshold_analysis(threshold_df: pd.DataFrame, save_dir: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(threshold_df["Threshold"], threshold_df["Apnea_Sensitivity"],
            marker="o", label="Apnea Sensitivity")
    ax.plot(threshold_df["Threshold"], threshold_df["Normal_Specificity"],
            marker="s", label="Normal Specificity")
    ax.plot(threshold_df["Threshold"], threshold_df["F1_Score"],
            marker="^", label="F1 Score")
    ax.plot(threshold_df["Threshold"], threshold_df["Balanced_Accuracy"],
            marker="D", linestyle="--", label="Balanced Accuracy")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Apnea Detection — Threshold Comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "apnea_threshold_analysis.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_probability_distribution(y_val, y_prob, val_groups, save_dir):
    """Box plots of apnea probability by recording and actual class."""
    prob_df = pd.DataFrame({
        "Recording": val_groups,
        "Actual": y_val,
        "Probability": y_prob,
    })

    recordings = sorted(np.unique(val_groups))
    fig, ax = plt.subplots(figsize=(max(8, len(recordings) * 1.2), 5))

    normal_probs = [
        prob_df[(prob_df["Recording"] == r) & (prob_df["Actual"] == 0)]["Probability"].values
        for r in recordings
    ]
    apnea_probs = [
        prob_df[(prob_df["Recording"] == r) & (prob_df["Actual"] == 1)]["Probability"].values
        for r in recordings
    ]

    positions_n = np.arange(len(recordings)) - 0.2
    positions_a = np.arange(len(recordings)) + 0.2

    bp1 = ax.boxplot(
        [p if len(p) else [np.nan] for p in normal_probs],
        positions=positions_n, widths=0.35,
        patch_artist=True,
        boxprops=dict(facecolor="lightblue"),
        medianprops=dict(color="blue"),
        showfliers=False,
    )
    bp2 = ax.boxplot(
        [p if len(p) else [np.nan] for p in apnea_probs],
        positions=positions_a, widths=0.35,
        patch_artist=True,
        boxprops=dict(facecolor="lightsalmon"),
        medianprops=dict(color="red"),
        showfliers=False,
    )

    ax.axhline(0.5, linestyle="--", color="gray", linewidth=0.8, label="Threshold 0.5")
    ax.set_xticks(np.arange(len(recordings)))
    ax.set_xticklabels(recordings, rotation=45)
    ax.set_xlabel("Recording")
    ax.set_ylabel("Apnea Probability")
    ax.set_title("Apnea Probability Distribution by Recording and Actual Class")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0], ax.lines[-1]],
              ["Normal", "Apnea", "Threshold 0.5"])
    plt.tight_layout()
    path = os.path.join(save_dir, "apnea_probability_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_recording_auc(auc_df: pd.DataFrame, save_dir: str):
    df_plot = auc_df.dropna(subset=["ROC_AUC"])
    fig, ax = plt.subplots(figsize=(max(8, len(df_plot) * 0.8), 5))
    colors = ["tomato" if v < 0.70 else "steelblue" for v in df_plot["ROC_AUC"]]
    ax.bar(df_plot["Recording"], df_plot["ROC_AUC"], color=colors)
    ax.axhline(0.70, linestyle="--", color="gray", linewidth=0.8, label="AUC=0.70")
    overall = auc_df["ROC_AUC"].mean()
    ax.axhline(overall, linestyle=":", color="orange", linewidth=1.2,
               label=f"Mean={overall:.3f}")
    ax.set_xlabel("Recording")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Per-Recording ROC-AUC — Apnea Detection")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = os.path.join(save_dir, "apnea_per_recording_auc.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the trained Apnea CNN model and generate plots"
    )
    parser.add_argument(
        "--data_path",
        default=DEFAULT_DATA_PATH,
        help="Path to apnea_ecg_processed.npz",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help="Path to trained .keras model",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=2,
        help="Which CV fold to use as validation set (default: 2)",
    )
    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("APNEA DETECTION — EVALUATION & PLOTS")
    print("=" * 60)
    print(f"Data  : {args.data_path}")
    print(f"Model : {args.model}")
    print(f"Fold  : {args.fold}")

    # Load data
    X_val_cnn, y_val, val_groups = load_validation_fold(args.data_path, args.fold)

    # Predict
    y_prob = predict(args.model, X_val_cnn)

    # Evaluate
    y_pred = print_evaluation_report(y_val, y_prob, threshold=0.5)
    threshold_df = threshold_analysis(y_val, y_prob)
    recording_df = per_recording_evaluation(y_val, y_prob, val_groups)
    auc_df = per_recording_auc(y_val, y_prob, val_groups)

    # Generate plots
    print("\nGenerating plots...")
    plot_confusion_matrix(y_val, y_pred, FIGURES_DIR)
    plot_threshold_analysis(threshold_df, FIGURES_DIR)
    plot_probability_distribution(y_val, y_prob, val_groups, FIGURES_DIR)
    plot_recording_auc(auc_df, FIGURES_DIR)

    print(f"\nAll plots saved to: {FIGURES_DIR}")
    print("EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
