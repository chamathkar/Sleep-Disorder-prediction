"""
Sleep Disorder & Insomnia EEG Prediction - CLI Tool
===================================================
Provides interactive or command-line prediction for both:
  1. Lifestyle-based Sleep Disorder Screening (SVM, KNN, XGBoost)
  2. EEG Polysomnography Insomnia Screening (.edf file analysis)
"""

import os
import sys
import argparse
import joblib
import pandas as pd
import numpy as np

from eeg_processing import analyze_eeg_file

SAMPLE_PROFILES = [
    {
        "Person": "Sample 1 (Doctor)",
        "Gender": "Male",
        "Age": 31,
        "Occupation": "Doctor",
        "Sleep Duration": 7.7,
        "Quality of Sleep": 7,
        "Physical Activity Level": 75,
        "Stress Level": 6,
        "BMI Category": "Normal",
        "Blood Pressure": "120/80",
        "Heart Rate": 70,
        "Daily Steps": 8000,
        "Expected": "None"
    },
    {
        "Person": "Sample 2 (Teacher)",
        "Gender": "Female",
        "Age": 44,
        "Occupation": "Teacher",
        "Sleep Duration": 6.6,
        "Quality of Sleep": 7,
        "Physical Activity Level": 45,
        "Stress Level": 4,
        "BMI Category": "Overweight",
        "Blood Pressure": "135/90",
        "Heart Rate": 65,
        "Daily Steps": 6000,
        "Expected": "Insomnia"
    },
    {
        "Person": "Sample 3 (Nurse)",
        "Gender": "Female",
        "Age": 59,
        "Occupation": "Nurse",
        "Sleep Duration": 8.2,
        "Quality of Sleep": 9,
        "Physical Activity Level": 75,
        "Stress Level": 3,
        "BMI Category": "Overweight",
        "Blood Pressure": "140/95",
        "Heart Rate": 68,
        "Daily Steps": 7000,
        "Expected": "Sleep Apnea"
    }
]

FEATURE_COLUMNS = [
    "Gender", "Age", "Occupation", "Sleep Duration",
    "Quality of Sleep", "Physical Activity Level", "Stress Level",
    "BMI Category", "Blood Pressure", "Heart Rate", "Daily Steps"
]


def predict_lifestyle(input_dict: dict, models_dir: str = "models/original"):
    svm_path = os.path.join(models_dir, "svm.joblib")
    knn_path = os.path.join(models_dir, "knn.joblib")
    xgb_path = os.path.join(models_dir, "xgboost.joblib")
    prep_path = os.path.join(models_dir, "preprocessor.joblib")
    enc_path = os.path.join(models_dir, "label_encoder.joblib")

    for p in [svm_path, prep_path, enc_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing artifact: {p}. Please run `python train.py` first."
            )

    svm = joblib.load(svm_path)
    preprocessor = joblib.load(prep_path)
    encoder = joblib.load(enc_path)

    df_in = pd.DataFrame([input_dict], columns=FEATURE_COLUMNS)
    transformed = preprocessor.transform(df_in)

    svm_pred = encoder.inverse_transform(svm.predict(transformed))[0]
    svm_proba = svm.predict_proba(transformed)[0]

    results = {
        "SVM": {
            "prediction": svm_pred,
            "probabilities": {cls: float(p) for cls, p in zip(encoder.classes_, svm_proba)}
        }
    }

    if os.path.exists(knn_path):
        knn = joblib.load(knn_path)
        knn_pred = encoder.inverse_transform(knn.predict(transformed))[0]
        results["KNN"] = {"prediction": knn_pred}

    if os.path.exists(xgb_path):
        xgb = joblib.load(xgb_path)
        xgb_pred = encoder.inverse_transform(xgb.predict(transformed))[0]
        results["XGBoost"] = {"prediction": xgb_pred}

    return results


def run_interactive_lifestyle():
    print("\n" + "=" * 55)
    print("INTERACTIVE SLEEP DISORDER SCREENING (LIFESTYLE)")
    print("=" * 55)
    try:
        gender = input("Gender (Male/Female) [Male]: ").strip() or "Male"
        age = int(input("Age (e.g. 35) [35]: ").strip() or "35")
        occupation = input("Occupation (Doctor/Teacher/Engineer/Nurse/etc.) [Engineer]: ").strip() or "Engineer"
        sleep_duration = float(input("Sleep Duration in hours (e.g. 6.5) [6.5]: ").strip() or "6.5")
        sleep_quality = int(input("Quality of Sleep (1-10) [6]: ").strip() or "6")
        activity = int(input("Physical Activity Level (minutes/day) [45]: ").strip() or "45")
        stress = int(input("Stress Level (1-10) [5]: ").strip() or "5")
        bmi = input("BMI Category (Normal/Normal Weight/Overweight/Obese) [Normal]: ").strip() or "Normal"
        bp = input("Blood Pressure (e.g. 120/80) [120/80]: ").strip() or "120/80"
        heart_rate = int(input("Heart Rate (bpm) [72]: ").strip() or "72")
        daily_steps = int(input("Daily Steps [7000]: ").strip() or "7000")

        profile = {
            "Gender": gender, "Age": age, "Occupation": occupation,
            "Sleep Duration": sleep_duration, "Quality of Sleep": sleep_quality,
            "Physical Activity Level": activity, "Stress Level": stress,
            "BMI Category": bmi, "Blood Pressure": bp,
            "Heart Rate": heart_rate, "Daily Steps": daily_steps
        }

        res = predict_lifestyle(profile)
        print("\n--- PREDICTION RESULTS ---")
        for model_name, info in res.items():
            print(f"  {model_name:10s} : {info['prediction']}")
            if "probabilities" in info:
                prob_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in info["probabilities"].items()])
                print(f"               ({prob_str})")

        if res["SVM"]["prediction"] == "Insomnia":
            print("\n[NOTE] Lifestyle model indicates Insomnia. Consider analyzing an EEG recording.")

    except Exception as e:
        print(f"Error during prediction: {e}")


def run_sample_tests():
    print("\n" + "=" * 65)
    print("RUNNING LIFESTYLE SAMPLE TEST PROFILES")
    print("=" * 65)
    for sample in SAMPLE_PROFILES:
        name = sample["Person"]
        expected = sample["Expected"]
        res = predict_lifestyle(sample)
        pred = res["SVM"]["prediction"]
        print(f"\n{name} -> Expected: {expected:12s} | SVM Predicted: {pred:12s}")
        if "probabilities" in res["SVM"]:
            p_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in res["SVM"]["probabilities"].items()])
            print(f"  Confidence: {p_str}")


def run_eeg_cli(edf_path: str, model_path: str = "models/dl_model/insomnia_model.pkl"):
    print("\n" + "=" * 65)
    print("EEG POLYSOMNOGRAPHY INSOMNIA PREDICTION")
    print("=" * 65)
    print(f"Analyzing EDF: {edf_path}")
    print(f"Model:         {model_path}")

    res = analyze_eeg_file(edf_path, model_path)
    print("\n--- ANALYSIS RESULTS ---")
    print(f"Final Classification:          {res['prediction']}")
    print(f"Average Insomnia Probability:  {res['probability']*100:.2f}%")
    print(f"Total 30s Epochs:              {res['total_epochs']}")
    print(f"Accepted Epochs:               {res['accepted_epochs']}")
    print(f"Rejected Epochs:               {res['rejected_epochs']}")
    print(f"Insomnia-classified Epochs:    {res['insomnia_epochs']}")
    print(f"Normal-classified Epochs:      {res['normal_epochs']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sleep ML CLI Prediction")
    parser.add_argument("--mode", choices=["interactive", "samples", "eeg"], default="interactive")
    parser.add_argument("--eeg_file", default=None, help="Path to EDF recording for insomnia detection")
    parser.add_argument("--models_dir", default="models/original")
    parser.add_argument("--dl_model", default="models/dl_model/insomnia_model.pkl")

    args = parser.parse_args()

    if args.eeg_file:
        run_eeg_cli(args.eeg_file, args.dl_model)
    elif args.mode == "samples":
        run_sample_tests()
    elif args.mode == "interactive":
        run_interactive_lifestyle()
