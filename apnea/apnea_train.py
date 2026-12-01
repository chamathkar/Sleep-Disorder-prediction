"""
apnea_train.py
==============
Trains a 1D CNN on preprocessed Apnea-ECG segments using
recording-level Stratified Group K-Fold cross-validation.

Requires: data/apnea_ecg_processed.npz  (created by apnea_preprocess.py)
Requires: TensorFlow ≥ 2.x  (see README for installation)

Architecture (per fold):
    Input(6000, 1)
    → Conv1D(32, 7) + BN + ReLU + MaxPool
    → Conv1D(64, 5) + BN + ReLU + MaxPool
    → Conv1D(128, 3) + BN + ReLU + MaxPool
    → GlobalAvgPool → Dense(64) + Dropout(0.5)
    → Dense(32) + Dropout(0.4)
    → Dense(1, sigmoid)

Usage:
    # Using system Python with TF installed:
    python apnea/apnea_train.py

    # Using uv if TF not in venv (Python ≤ 3.12 required for TF):
    uv run --python 3.11 --with tensorflow --with keras python apnea/apnea_train.py

    # With custom paths:
    python apnea/apnea_train.py --data_path data/apnea_ecg_processed.npz --fold 2
"""

import os
import gc
import argparse

import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DEFAULT_DATA_PATH = os.path.join(PROJECT_DIR, "data", "apnea_ecg_processed.npz")
DEFAULT_MODEL_DIR = os.path.join(PROJECT_DIR, "models", "dl_model")

FS = 100
SEGMENT_LENGTH = 60 * FS       # 6000 samples


# ---------------------------------------------------------------------------
# Per-segment Z-score normalization
# ---------------------------------------------------------------------------
def normalize_segments(data: np.ndarray) -> np.ndarray:
    """
    Apply independent Z-score normalization to each ECG segment.
    Prevents CNN from seeing absolute amplitude differences between recordings.
    """
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    return ((data - mean) / np.maximum(std, 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# CNN model builder (requires TensorFlow)
# ---------------------------------------------------------------------------
def build_apnea_cnn():
    """
    Build and compile the 1D CNN for ECG-based Apnea detection.

    Architecture:
        3 × (Conv1D + BatchNorm + ReLU + MaxPool)
        → GlobalAvgPool → Dense(64, Dropout 0.5) → Dense(32, Dropout 0.4) → sigmoid
    """
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Input, Conv1D, MaxPooling1D, BatchNormalization,
        ReLU, Dropout, GlobalAveragePooling1D, Dense,
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l2

    model = Sequential([
        Input(shape=(SEGMENT_LENGTH, 1)),

        # Block 1 — coarse temporal features
        Conv1D(32, 7, padding="same", use_bias=False, kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        ReLU(),
        MaxPooling1D(2),

        # Block 2 — mid-level features
        Conv1D(64, 5, padding="same", use_bias=False, kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        ReLU(),
        MaxPooling1D(2),

        # Block 3 — fine-grained features
        Conv1D(128, 3, padding="same", use_bias=False, kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        ReLU(),
        MaxPooling1D(2),

        # Feature aggregation
        GlobalAveragePooling1D(),

        # Classifier head
        Dense(64, activation="relu", kernel_regularizer=l2(1e-4)),
        Dropout(0.5),
        Dense(32, activation="relu"),
        Dropout(0.4),

        # Binary output
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    return model


# ---------------------------------------------------------------------------
# Load and split dataset
# ---------------------------------------------------------------------------
def load_dataset(data_path: str):
    """Load preprocessed apnea_ecg_processed.npz and return X, y, groups."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Preprocessed data not found: {data_path}\n"
            "Run apnea_preprocess.py first."
        )

    data = np.load(data_path)
    X = data["X"]           # (N, 6000) float32 ECG segments
    y = data["y"]           # (N,)       int32   labels
    groups = data["groups"] # (N,)       str     recording IDs

    print("=" * 60)
    print("DATASET LOADED")
    print("=" * 60)
    print(f"X shape         : {X.shape}")
    print(f"y shape         : {y.shape}")
    print(f"Normal segments : {np.sum(y == 0)}")
    print(f"Apnea segments  : {np.sum(y == 1)}")
    print(f"Recordings      : {len(np.unique(groups))}")

    return X, y, groups


def build_cv_splits(X, y, groups, n_splits=5, random_state=42):
    """
    Create recording-level Stratified Group K-Fold splits.
    Keeps c05 and c06 together (they are parts of the same recording).
    """
    groups_for_cv = groups.astype(str).copy()
    groups_for_cv[np.isin(groups_for_cv, ["c05", "c06"])] = "c05_c06"

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_folds = list(sgkf.split(X, y, groups_for_cv))

    print(f"\n{n_splits}-fold group-aware split (c05+c06 merged):")
    for i, (train_idx, val_idx) in enumerate(cv_folds, start=1):
        print(
            f"  Fold {i}: train={len(train_idx)} segs, "
            f"val={len(val_idx)} segs, "
            f"val_recs={np.unique(groups_for_cv[val_idx]).tolist()}"
        )

    return cv_folds, groups_for_cv


# ---------------------------------------------------------------------------
# Train one fold
# ---------------------------------------------------------------------------
def train_fold(fold_number, train_idx, val_idx, X, y, model_dir: str):
    """
    Normalize, reshape, build CNN, train, evaluate, and save one fold.
    Returns validation predictions.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

    print(f"\n{'='*60}")
    print(f"FOLD {fold_number} — Training")
    print(f"{'='*60}")

    # --- Split and normalize ---
    X_train = normalize_segments(X[train_idx])
    X_val = normalize_segments(X[val_idx])
    y_train = y[train_idx]
    y_val = y[val_idx]

    # Add CNN channel dimension: (N, 6000) → (N, 6000, 1)
    X_train_cnn = X_train[..., np.newaxis]
    X_val_cnn = X_val[..., np.newaxis]

    print(f"  Train: {X_train_cnn.shape}, Normal={np.sum(y_train==0)}, Apnea={np.sum(y_train==1)}")
    print(f"  Val  : {X_val_cnn.shape},   Normal={np.sum(y_val==0)},   Apnea={np.sum(y_val==1)}")

    # --- Balanced class weights ---
    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"  Class weights: Normal={class_weights[0]:.3f}, Apnea={class_weights[1]:.3f}")

    # --- Build CNN ---
    model = build_apnea_cnn()

    # --- Configure callbacks ---
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"best_clean_apnea_cnn_fold_{fold_number}.keras")

    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=8,
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, min_lr=1e-5, verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path, monitor="val_loss",
            save_best_only=True, verbose=1,
        ),
    ]

    # --- Train ---
    history = model.fit(
        X_train_cnn, y_train,
        validation_data=(X_val_cnn, y_val),
        epochs=50,
        batch_size=32,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # --- Evaluate ---
    y_val_prob = model.predict(X_val_cnn, verbose=0).ravel()
    y_val_pred = (y_val_prob >= 0.5).astype(int)

    acc = accuracy_score(y_val, y_val_pred)
    auc = roc_auc_score(y_val, y_val_prob)
    f1 = f1_score(y_val, y_val_pred, zero_division=0)
    cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    print(f"\n  Fold {fold_number} Results:")
    print(f"    Accuracy    : {acc:.4f}")
    print(f"    ROC-AUC     : {auc:.4f}")
    print(f"    F1 Score    : {f1:.4f}")
    print(f"    Sensitivity : {sensitivity:.4f}")
    print(f"    Specificity : {specificity:.4f}")
    print(f"  Best model saved: {model_path}")

    fold_result = {
        "fold": fold_number,
        "val_accuracy": acc,
        "val_roc_auc": auc,
        "val_f1": f1,
        "val_sensitivity": sensitivity,
        "val_specificity": specificity,
        "model_path": model_path,
    }

    # Clean up memory between folds
    del model, X_train_cnn, X_val_cnn
    gc.collect()
    tf.keras.backend.clear_session()

    return fold_result, val_idx, y_val, y_val_prob


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train 1D CNN for Apnea detection on ECG segments"
    )
    parser.add_argument(
        "--data_path",
        default=DEFAULT_DATA_PATH,
        help="Path to apnea_ecg_processed.npz",
    )
    parser.add_argument(
        "--model_dir",
        default=DEFAULT_MODEL_DIR,
        help="Directory to save trained models",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Train only this fold number (1–5). Default: train all 5 folds.",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("APNEA DETECTION — CNN TRAINING PIPELINE")
    print("=" * 60)
    print(f"Data      : {args.data_path}")
    print(f"Model dir : {args.model_dir}")
    print(f"Fold      : {'ALL' if args.fold is None else args.fold}")

    # Check TF availability
    try:
        import tensorflow as tf
        print(f"TensorFlow: {tf.__version__}")
        gpus = tf.config.list_physical_devices("GPU")
        print(f"GPUs      : {gpus if gpus else 'None (CPU only)'}")
    except ImportError:
        print("[ERROR] TensorFlow is not installed.")
        print("Install via: uv run --python 3.11 --with tensorflow python apnea/apnea_train.py")
        return

    X, y, groups = load_dataset(args.data_path)
    cv_folds, groups_for_cv = build_cv_splits(X, y, groups, args.n_splits)

    fold_results = []
    oof_probs = np.full(len(y), np.nan)
    oof_labels = np.full(len(y), -1)

    for fold_number, (train_idx, val_idx) in enumerate(cv_folds, start=1):
        if args.fold is not None and fold_number != args.fold:
            continue

        result, v_idx, v_y, v_prob = train_fold(
            fold_number, train_idx, val_idx, X, y, args.model_dir
        )
        fold_results.append(result)
        oof_probs[v_idx] = v_prob
        oof_labels[v_idx] = v_y

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)
    for r in fold_results:
        print(
            f"  Fold {r['fold']}: ACC={r['val_accuracy']:.4f}, "
            f"AUC={r['val_roc_auc']:.4f}, F1={r['val_f1']:.4f}, "
            f"Sens={r['val_sensitivity']:.4f}, Spec={r['val_specificity']:.4f}"
        )

    if len(fold_results) > 1:
        avg_auc = np.mean([r["val_roc_auc"] for r in fold_results])
        avg_f1 = np.mean([r["val_f1"] for r in fold_results])
        print(f"\n  Mean ROC-AUC : {avg_auc:.4f}")
        print(f"  Mean F1      : {avg_f1:.4f}")

    print("\nTRAINING COMPLETE")
    print(f"Models saved in: {args.model_dir}")


if __name__ == "__main__":
    main()
