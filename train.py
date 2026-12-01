"""
Sleep Disorder Classification - Training Pipeline
==================================================
Trains and evaluates machine learning models on the Sleep Health and Lifestyle dataset:
  1. Data Ingestion & Missing Value Imputation
  2. Stratified 70/20/10 Dataset Splitting
  3. Preprocessing (MinMaxScaler + OneHotEncoder in ColumnTransformer)
  4. SMOTE-NC Synthetic Balancing
  5. Multi-Model Training (SVM, KNN, XGBoost, Random Forest)
  6. Equal-Weight Probability Ensemble Evaluation
  7. Artifact Export for Streamlit App and Deployment
"""

import os
import sys
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTENC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Feature definitions
NUMERIC_FEATURES = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Blood Pressure"
]

ALL_PREDICTOR_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Sleep Disorder"
IDENTIFIER_COLUMN = "Person ID"


def load_and_clean_data(data_path: str):
    """Loads CSV and applies target standardization."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    df_clean = df.copy()

    # Documented target encoding: missing label implies no disorder ("None")
    df_clean[TARGET_COLUMN] = df_clean[TARGET_COLUMN].fillna("None")

    # Drop identifier
    cols_to_drop = [c for c in [TARGET_COLUMN, IDENTIFIER_COLUMN] if c in df_clean.columns]
    X = df_clean.drop(columns=cols_to_drop).copy()
    y = df_clean[TARGET_COLUMN].copy()

    return df_clean, X, y


def build_preprocessor():
    """Builds a scikit-learn ColumnTransformer for numerical and categorical features."""
    numeric_transformer = Pipeline(steps=[("scaler", MinMaxScaler())])
    categorical_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    return preprocessor


def get_base_models():
    """Instantiates the primary research classifiers."""
    rf_model = RandomForestClassifier(
        n_estimators=321,
        random_state=42,
        criterion="gini",
        max_depth=7,
        min_samples_split=0.9,
        min_samples_leaf=0.9,
        bootstrap=True,
        n_jobs=-1
    )

    svm_model = SVC(
        C=1.0,
        kernel="poly",
        degree=5,
        gamma="scale",
        probability=True,
        random_state=42
    )

    knn_model = KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        algorithm="kd_tree",
        n_jobs=-1
    )

    xgb_model = XGBClassifier(
        n_estimators=249,
        random_state=65,
        objective="multi:softprob",
        num_class=3,
        max_depth=7,
        eval_metric="mlogloss",
        n_jobs=-1
    )

    return {
        "SVM": svm_model,
        "KNN": knn_model,
        "XGBoost": xgb_model,
        "Random Forest": rf_model
    }


def equal_weight_voting(models: dict, X_data: np.ndarray, num_classes: int):
    """Ensemble prediction via equal-weight probability averaging."""
    probs_list = []
    for name, model in models.items():
        probs = model.predict_proba(X_data)
        aligned = np.zeros((len(X_data), num_classes))
        for idx, cls_label in enumerate(model.classes_):
            aligned[:, int(cls_label)] = probs[:, idx]
        probs_list.append(aligned)

    avg_probs = np.mean(probs_list, axis=0)
    preds = np.argmax(avg_probs, axis=1)
    return preds, avg_probs


def run_training_pipeline(
    data_path: str = "data/Sleep_health_and_lifestyle_dataset.csv",
    output_dir: str = "models",
    results_dir: str = "results"
):
    print("=" * 65)
    print("SLEEP DISORDER CLASSIFICATION: TRAINING PIPELINE")
    print("=" * 65)

    # 1. Load Data
    print(f"\n[1/7] Loading dataset from: {data_path}")
    df_clean, X, y = load_and_clean_data(data_path)
    print(f"      Total records: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"      Target distribution:\n{y.value_counts().to_string()}")

    # 2. Stratified 70/20/10 Split
    print("\n[2/7] Splitting dataset (70% Train, 20% Val, 10% Test)...")
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # First split 10% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y_encoded, test_size=0.10, random_state=42, stratify=y_encoded
    )
    # Remaining 90% -> 70% train and 20% val (2/9 of 90% is 20%)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=2/9, random_state=42, stratify=y_train_val
    )

    print(f"      Train: {len(X_train)} ({len(X_train)/len(X):.1%})")
    print(f"      Val:   {len(X_val)} ({len(X_val)/len(X):.1%})")
    print(f"      Test:  {len(X_test)} ({len(X_test)/len(X):.1%})")

    # 3. Preprocessing
    print("\n[3/7] Fitting Preprocessor (ColumnTransformer) on Training Set...")
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    print(f"      Encoded feature count: {X_train_processed.shape[1]}")

    # 4. SMOTE-NC Balancing on Training Data
    print("\n[4/7] Applying SMOTE-NC to Training Data...")
    cat_indices = [X_train.columns.get_loc(c) for c in CATEGORICAL_FEATURES]
    smotenc = SMOTENC(categorical_features=cat_indices, random_state=42)
    X_train_smote_raw, y_train_smote = smotenc.fit_resample(X_train, y_train)
    X_train_smote_processed = preprocessor.transform(X_train_smote_raw)
    print(f"      Training size after SMOTE-NC: {len(X_train_smote_raw)} records")

    # 5. Train Models on Original Data
    print("\n[5/7] Training Models on Original Data...")
    base_models = get_base_models()
    trained_original_models = {}

    for name, model in base_models.items():
        print(f"      Training {name}...", end=" ")
        model.fit(X_train_processed, y_train)
        trained_original_models[name] = model

        val_preds = model.predict(X_val_processed)
        val_acc = accuracy_score(y_val, val_preds)
        print(f"Val Acc: {val_acc:.4f}")

    # Train Models on SMOTE-NC Data
    print("\n      Training Models on SMOTE-NC Data...")
    trained_smote_models = {}
    for name, model in base_models.items():
        smote_model = clone(model)
        smote_model.fit(X_train_smote_processed, y_train_smote)
        trained_smote_models[name] = smote_model
        val_preds = smote_model.predict(X_val_processed)
        val_acc = accuracy_score(y_val, val_preds)
        print(f"      SMOTE {name} -> Val Acc: {val_acc:.4f}")

    # 6. Test Set Evaluation
    print("\n[6/7] Evaluating Classifiers on Independent 10% Test Set...")
    eval_records = []
    for exp_name, models_dict, X_data in [
        ("Original", trained_original_models, X_test_processed),
        ("SMOTE-NC", trained_smote_models, X_test_processed)
    ]:
        for model_name, model in models_dict.items():
            preds = model.predict(X_data)
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, average="macro", zero_division=0)
            rec = recall_score(y_test, preds, average="macro", zero_division=0)
            f1 = f1_score(y_test, preds, average="macro", zero_division=0)

            eval_records.append({
                "Experiment": exp_name,
                "Model": model_name,
                "Accuracy (%)": round(acc * 100, 2),
                "Macro Precision": round(prec, 4),
                "Macro Recall": round(rec, 4),
                "Macro F1": round(f1, 4)
            })

    results_df = pd.DataFrame(eval_records)
    print("\n" + "=" * 70)
    print(results_df.to_string(index=False))
    print("=" * 70)

    # Champion Model Evaluation: SVM (Original)
    champion_svm = trained_original_models["SVM"]
    svm_test_preds = champion_svm.predict(X_test_processed)
    svm_acc = accuracy_score(y_test, svm_test_preds)
    print(f"\nChampion Model: SVM (Original Data) — Test Accuracy: {svm_acc*100:.2f}%")
    print("\nSVM Classification Report:")
    print(classification_report(y_test, svm_test_preds, target_names=label_encoder.classes_))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, svm_test_preds))

    # 7. Save Artifacts
    print("\n[7/7] Saving Model Artifacts...")
    orig_dir = os.path.join(output_dir, "original")
    smote_dir = os.path.join(output_dir, "smote")
    tables_dir = os.path.join(results_dir, "tables")

    os.makedirs(orig_dir, exist_ok=True)
    os.makedirs(smote_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # Save Original Models
    joblib.dump(champion_svm, os.path.join(orig_dir, "svm.joblib"))
    joblib.dump(trained_original_models["KNN"], os.path.join(orig_dir, "knn.joblib"))
    joblib.dump(trained_original_models["XGBoost"], os.path.join(orig_dir, "xgboost.joblib"))
    joblib.dump(preprocessor, os.path.join(orig_dir, "preprocessor.joblib"))
    joblib.dump(label_encoder, os.path.join(orig_dir, "label_encoder.joblib"))

    # Also save dedicated final_svm directory for notebook parity
    final_svm_dir = os.path.join(output_dir, "final_svm_94_74")
    os.makedirs(final_svm_dir, exist_ok=True)
    joblib.dump(champion_svm, os.path.join(final_svm_dir, "svm_model.joblib"))
    joblib.dump(preprocessor, os.path.join(final_svm_dir, "recovered_fitted_preprocessor.joblib"))
    joblib.dump(preprocessor, os.path.join(final_svm_dir, "preprocessor.joblib"))
    joblib.dump(label_encoder, os.path.join(final_svm_dir, "label_encoder.joblib"))

    # Save SMOTE Models
    joblib.dump(trained_smote_models["SVM"], os.path.join(smote_dir, "svm.joblib"))
    joblib.dump(trained_smote_models["KNN"], os.path.join(smote_dir, "knn.joblib"))
    joblib.dump(trained_smote_models["XGBoost"], os.path.join(smote_dir, "xgboost.joblib"))
    joblib.dump(preprocessor, os.path.join(smote_dir, "preprocessor.joblib"))
    joblib.dump(label_encoder, os.path.join(smote_dir, "label_encoder.joblib"))

    # Metadata
    metadata = {
        "model": "Support Vector Machine",
        "experiment": "Original dataset",
        "test_accuracy": round(svm_acc, 4),
        "test_samples": len(y_test),
        "classes": list(label_encoder.classes_),
        "saved_at": datetime.now().isoformat(),
        "parameters": champion_svm.get_params()
    }
    with open(os.path.join(orig_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4, default=str)

    # Save Tables
    results_df.to_csv(os.path.join(tables_dir, "final_model_comparison.csv"), index=False)

    print("\nSUCCESS: All models and preprocessors saved to:")
    print(f"  - {orig_dir}/")
    print(f"  - {final_svm_dir}/")
    print(f"  - {smote_dir}/")
    print(f"  - {tables_dir}/final_model_comparison.csv")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sleep Disorder Classification Models")
    parser.add_argument(
        "--data_path",
        default="data/Sleep_health_and_lifestyle_dataset.csv",
        help="Path to raw dataset CSV"
    )
    parser.add_argument(
        "--output_dir",
        default="models",
        help="Directory to save trained model artifacts"
    )
    parser.add_argument(
        "--results_dir",
        default="results",
        help="Directory to save evaluation reports"
    )
    args = parser.parse_args()

    run_training_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        results_dir=args.results_dir
    )
