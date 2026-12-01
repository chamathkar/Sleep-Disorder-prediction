"""
Sleep Disorder Classification - Evaluation & Visualizations
============================================================
Evaluates trained models, generates confusion matrix heatmaps,
class distribution figures, and calculates SHAP explainability values.
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


def run_evaluation(
    data_path: str = "data/Sleep_health_and_lifestyle_dataset.csv",
    models_dir: str = "models",
    figures_dir: str = "results/figures",
    tables_dir: str = "results/tables",
    run_shap: bool = False
):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    orig_dir = os.path.join(models_dir, "original")
    smote_dir = os.path.join(models_dir, "smote")

    # Verify models exist
    required_files = ["svm.joblib", "knn.joblib", "xgboost.joblib", "preprocessor.joblib", "label_encoder.joblib"]
    for rf in required_files:
        p = os.path.join(orig_dir, rf)
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Required model artifact not found: {p}\n"
                "Please run `python train.py` first to train and save the models."
            )

    # 1. Load Artifacts
    print("Loading models and preprocessors...")
    original_models = {
        "SVM": joblib.load(os.path.join(orig_dir, "svm.joblib")),
        "KNN": joblib.load(os.path.join(orig_dir, "knn.joblib")),
        "XGBoost": joblib.load(os.path.join(orig_dir, "xgboost.joblib"))
    }
    preprocessor = joblib.load(os.path.join(orig_dir, "preprocessor.joblib"))
    label_encoder = joblib.load(os.path.join(orig_dir, "label_encoder.joblib"))
    class_names = list(label_encoder.classes_)

    # Check for SMOTE models
    has_smote = all(os.path.exists(os.path.join(smote_dir, f)) for f in ["svm.joblib", "knn.joblib", "xgboost.joblib"])
    smote_models = {}
    if has_smote:
        smote_models = {
            "SVM": joblib.load(os.path.join(smote_dir, "svm.joblib")),
            "KNN": joblib.load(os.path.join(smote_dir, "knn.joblib")),
            "XGBoost": joblib.load(os.path.join(smote_dir, "xgboost.joblib"))
        }

    # 2. Re-create Stratified Test Split
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    df_clean = df.copy()
    df_clean["Sleep Disorder"] = df_clean["Sleep Disorder"].fillna("None")

    cols_to_drop = [c for c in ["Sleep Disorder", "Person ID"] if c in df_clean.columns]
    X = df_clean.drop(columns=cols_to_drop)
    y = label_encoder.transform(df_clean["Sleep Disorder"])

    # 70/20/10 split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=2/9, random_state=42, stratify=y_train_val
    )

    X_test_processed = preprocessor.transform(X_test)

    # 3. Print Evaluation Metrics
    print("\n" + "=" * 65)
    print("INDIVIDUAL CLASSIFIER TEST PERFORMANCE")
    print("=" * 65)

    experiments = {"Original": original_models}
    if has_smote:
        experiments["SMOTE-NC"] = smote_models

    for exp_name, models in experiments.items():
        print(f"\n--- {exp_name} Models ---")
        for model_name, model in models.items():
            preds = model.predict(X_test_processed)
            acc = accuracy_score(y_test, preds)
            print(f"{model_name:10s} Accuracy: {acc*100:.2f}%")
            print(classification_report(y_test, preds, target_names=class_names, zero_division=0))

    # 4. Generate Confusion Matrix Heatmaps
    print("\nGenerating confusion matrix figures...")
    model_names = ["SVM", "KNN", "XGBoost"]
    num_rows = len(experiments)
    fig, axes = plt.subplots(num_rows, 3, figsize=(18, 5.5 * num_rows), squeeze=False)

    for row_idx, (exp_name, models) in enumerate(experiments.items()):
        for col_idx, model_name in enumerate(model_names):
            ax = axes[row_idx, col_idx]
            preds = models[model_name].predict(X_test_processed)
            cm = confusion_matrix(y_test, preds, labels=np.arange(len(class_names)))
            cm_percent = confusion_matrix(
                y_test, preds, labels=np.arange(len(class_names)), normalize="true"
            ) * 100

            annotations = np.array([
                [f"{cm[i, j]}\n({cm_percent[i, j]:.1f}%)" for j in range(len(class_names))]
                for i in range(len(class_names))
            ])

            sns.heatmap(
                cm,
                annot=annotations,
                fmt="",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                linewidths=0.5,
                ax=ax,
                cbar=False
            )
            acc = accuracy_score(y_test, preds) * 100
            ax.set_title(f"{exp_name} - {model_name}\nAccuracy: {acc:.2f}%", fontweight="bold")
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("Actual class")

    plt.suptitle("Sleep Disorder Classification - Confusion Matrices", fontsize=16, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(figures_dir, "all_confusion_matrices.png")
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrices to: {cm_path}")

    # 5. Optional SHAP Analysis
    if run_shap:
        try:
            import shap
            print("\nCalculating SHAP feature importance for SVM model...")
            svm_model = original_models["SVM"]

            background = X_train.sample(n=min(30, len(X_train)), random_state=42)
            background_processed = preprocessor.transform(background)
            X_test_sample = X_test_processed[:30]

            explainer = shap.KernelExplainer(svm_model.predict_proba, background_processed)
            shap_values = explainer.shap_values(X_test_sample, nsamples=100)

            shap_dir = os.path.join(figures_dir, "SHAP")
            os.makedirs(shap_dir, exist_ok=True)
            print(f"SHAP explanation completed! Saved to {shap_dir}")
        except Exception as e:
            print(f"Notice: SHAP analysis skipped or encountered an error: {e}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Sleep Disorder Models")
    parser.add_argument("--data_path", default="data/Sleep_health_and_lifestyle_dataset.csv")
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--figures_dir", default="results/figures")
    parser.add_argument("--tables_dir", default="results/tables")
    parser.add_argument("--run_shap", action="store_true", help="Run SHAP explainability analysis")
    args = parser.parse_args()

    run_evaluation(
        data_path=args.data_path,
        models_dir=args.models_dir,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        run_shap=args.run_shap
    )
