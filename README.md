# 🌙 Multi-Modal Sleep Disorder Screening Platform

A 3-stage Machine Learning, Signal Processing, and Deep Learning platform for clinical sleep screening migrated from Jupyter Notebook (`Sleep ML.ipynb`) to a clean, modular Python architecture with a dedicated **Streamlit Web UI**.

---

## 📌 Architecture & Clinical Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       STAGE 1: LIFESTYLE SCREENING                          │
│                                                                             │
│  Inputs: Age, Gender, Sleep Duration, Sleep Quality, Activity Level,        │
│          Stress, BMI, Blood Pressure, Heart Rate, Daily Steps               │
│  Model:  Support Vector Machine (Poly degree 5, C=1.0)                      │
│  Accuracy: 94.74% on independent 10% test set                              │
│  Output: None / Insomnia / Sleep Apnea                                      │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      │
                   Conditional User-Initiated Transition
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
      (If Insomnia is predicted)             (If Sleep Apnea is predicted)
                   │                                     │
   User clicks: "🧠 Analyse the EEG signals"  User clicks: "❤️ Analyse the ECG signals"
                   ▼                                     ▼
┌─────────────────────────────────────┐ ┌─────────────────────────────────────┐
│  STAGE 2: INSOMNIA EEG ANALYSIS     │ │   STAGE 3: SLEEP APNEA ECG ANALYSIS │
│                                     │ │                                     │
│ Inputs: Polysomnography .edf        │ │ Inputs: PhysioNet WFDB (.dat, .hea, │
│         (C4A1 EEG channel)          │ │         .apn reference annotations) │
│ Preprocessing:                      │ │ Preprocessing:                      │
│  - Resampling to 128 Hz             │ │  - 0.5–40 Hz Butterworth Bandpass   │
│  - 0.5–45 Hz Bandpass Filter        │ │  - 60-second windowing (6,000 pts)  │
│  - 30s epoching & quality rejection │ │  - Per-segment Z-score normalization│
│ Feature Extraction:                 │ │ Model:                              │
│  - 18 spectral & Hjorth features    │ │  - 1D Deep CNN (Conv1D + BatchNorm  │
│ Model:                              │ │    + MaxPool + GlobalAvgPool + Dense│
│  - Insomnia Classifier Pipeline     │ │ Output:                             │
│ Output: Probability & Epoch summary │ │  - Segment metrics & WFDB confusion │
└─────────────────────────────────────┘ └─────────────────────────────────────┘
```

---

## 📂 Project Directory Structure

```text
CAPSTONE/
├── app.py                     # Standalone Streamlit Web UI (All 3 Stages)
├── train.py                   # Complete training pipeline (Data cleaning, SMOTE-NC, SVM/KNN/XGB, model export)
├── evaluate.py                # Evaluation scripts, confusion matrix heatmaps, classification reports
├── eeg_processing.py          # Modular signal processing & 18-feature extraction engine for .edf files
├── predict_cli.py             # Interactive CLI tool for testing predictions without launching a browser
├── requirements.txt           # Python dependencies list
├── README.md                  # Comprehensive documentation and run guide
├── venv/                      # Local Python Virtual Environment
├── data/
│   ├── Sleep_health_and_lifestyle_dataset.csv  # Lifestyle training dataset
│   ├── smotenc_training_data.csv               # Balanced training dataset
│   ├── EEG_feature_dataset.csv                 # EEG spectral feature dataset (Mendeley + MIT-BIH)
│   ├── apnea_ecg_processed.npz                 # Preprocessed Apnea-ECG segments (from apnea_preprocess.py)
│   ├── eeg_samples/                            # Polysomnography EDF test files
│   │   ├── insomnia_patient_01.edf
│   │   ├── insomnia_patient_02.edf
│   │   └── normal_patient_01.edf
│   ├── apnea_dataset/                          # PhysioNet Apnea-ECG WFDB records (a01–a20, b01–b05, c01–c10)
│   │   ├── a01.dat, a01.hea, a01.apn   ...
│   │   └── c10.dat, c10.hea, c10.apn
│   └── apnea_samples/                          # Subset of PhysioNet records used by the Streamlit app
│       ├── sample_1/ (a01.dat, a01.hea, a01.apn)
│       ├── sample_2/ (a12.dat, a12.hea, a12.apn)
│       └── sample_normal/ (a02.dat, a02.hea, a02.apn)
├── insomnia/                                   # EEG Insomnia model — training & evaluation scripts
│   ├── insomnia_train.py                       # Load CSV → clean → 5-fold CV → save insomnia_model.pkl
│   └── insomnia_evaluate.py                    # Confusion matrix, ROC curve, PR curve, feature importance
├── apnea/                                      # ECG Sleep Apnea model — preprocessing, training, evaluation
│   ├── apnea_preprocess.py                     # Load WFDB → bandpass filter → segment → save .npz
│   ├── apnea_train.py                          # Build 1D CNN → group-aware CV → save .keras model
│   └── apnea_evaluate.py                       # Threshold analysis, per-recording breakdown, plots
├── models/
│   ├── original/              # Trained models, fitted preprocessors, label encoder
│   │   ├── svm.joblib
│   │   ├── knn.joblib
│   │   ├── xgboost.joblib
│   │   ├── preprocessor.joblib
│   │   ├── label_encoder.joblib
│   │   └── metadata.json
│   └── dl_model/
│       ├── insomnia_model.pkl                 # Pre-trained EEG Insomnia model
│       ├── best_clean_apnea_cnn_fold_2.keras  # Pre-trained Apnea-ECG 1D CNN
│       └── apnea_cnn_weights.npz              # Optimized weights for zero-dependency inference
└── results/
    ├── figures/
    │   ├── insomnia/          # Confusion matrix, ROC curve, PR curve, feature importance
    │   └── apnea/             # Confusion matrix, threshold analysis, per-recording AUC
    ├── insomnia_subject_predictions.csv
    ├── insomnia_epoch_predictions.csv
    └── insomnia_metrics.json
```

---

## 🚀 How to Run `app.py`

### 1. Open Terminal or PowerShell in the Project Directory
```powershell
cd "c:\Users\chama\OneDrive\Desktop\CAPSTONE"
```

### 2. Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```
*(If PowerShell displays a script execution policy restriction, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and then run the activate command again).*

### 3. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
*(Alternatively, you can run directly without activating via: `.\venv\Scripts\python.exe -m streamlit run app.py`)*

The application will launch in your default web browser at:
**`http://localhost:8501`**

---

## 🎮 How to Test the Workflow in the UI

### Step 1: Lifestyle Screening (Page 1)
- Click **Sample 1 (Normal)**, **Sample 2 (Insomnia)**, or **Sample 3 (Sleep Apnea)** to instantly load pre-validated patient measurements, or manually enter values in the form.
- Click **"🔍 Predict Sleep Disorder"**.
- The lifestyle prediction will appear:
  - If **Insomnia** is predicted: A warning box appears along with the button **"🧠 Analyse the EEG signals"**. Clicking this button navigates to Stage 2.
  - If **Sleep Apnea** is predicted: A warning box appears along with the button **"❤️ Analyse the ECG signals"**. Clicking this button navigates to Stage 3.
  - If **None** is predicted: A success notification is displayed.
  - *Note: Navigation occurs strictly after the user clicks the corresponding analysis button.*

### Step 2: Insomnia EEG Analysis (Page 2)
- Select one of the pre-loaded benchmark EDF recordings (`Sample 1`, `Sample 2`, or `Sample 3`) or upload a custom `.edf` recording containing channel `C4A1`.
- Click **"▶️ Run Insomnia EEG Analysis"**.
- The application automatically resamples to 128 Hz, filters (0.5–45 Hz bandpass), segments 30s epochs, computes 18 spectral/Hjorth features, and displays the insomnia probability, progress gauge, and epoch summary.

### Step 3: Sleep Apnea ECG Analysis (Page 3)
- Select a benchmark PhysioNet ECG recording (`Apnea Sample 1 (a01)`, `Apnea Sample 2 (a12)`, or `Normal Sample (a02)`) or upload a custom triplet (`.dat`, `.hea`, `.apn`).
- Click **"▶️ Run Sleep Apnea ECG Analysis"**.
- The application filters the ECG (0.5–40 Hz), extracts 60s windows, normalizes with Z-score, runs the 1D Deep CNN inference, and displays overall apnea risk, segment metrics, accuracy, precision, recall, F1-score, and a confusion matrix.
- Click **"← Back to Lifestyle Screening"** anytime to return to Stage 1.

---

## 🧪 Retraining the Models (Optional)

> These scripts are **not needed** to run the Streamlit app — pre-trained models are already in `models/`. Use them only if you want to retrain from scratch.

### Insomnia EEG Model

```powershell
# 1. Place EEG_feature_dataset.csv in data/
# 2. Train (saves insomnia_model.pkl + results/)
.\venv\Scripts\python.exe insomnia\insomnia_train.py --data_path data\EEG_feature_dataset.csv

# 3. Generate evaluation plots
.\venv\Scripts\python.exe insomnia\insomnia_evaluate.py
```

### Sleep Apnea ECG Model

> **Requires TensorFlow** — use `uv run --python 3.11` if TF is not in your venv (Python 3.15 incompatible with TF wheels).

```powershell
# 1. Place PhysioNet Apnea-ECG files (.dat/.hea/.apn) in data/apnea_dataset/
# 2. Preprocess recordings into segments
.\venv\Scripts\python.exe apnea\apnea_preprocess.py --dataset_dir data\apnea_dataset

# 3. Train the CNN (requires TF — use uv if needed)
uv run --python 3.11 --with tensorflow python apnea/apnea_train.py --fold 2

# 4. Evaluate the trained model
uv run --python 3.11 --with tensorflow python apnea/apnea_evaluate.py --fold 2
```

### Script Reference

| Script | Purpose | Key Args |
|--------|---------|----------|
| `insomnia/insomnia_train.py` | Train insomnia LR classifier | `--data_path`, `--output_path` |
| `insomnia/insomnia_evaluate.py` | Generate insomnia plots | `--predictions`, `--model` |
| `apnea/apnea_preprocess.py` | Preprocess WFDB → `.npz` | `--dataset_dir`, `--output_dir` |
| `apnea/apnea_train.py` | Train 1D CNN (requires TF) | `--data_path`, `--fold`, `--model_dir` |
| `apnea/apnea_evaluate.py` | Evaluate CNN (requires TF) | `--data_path`, `--model`, `--fold` |
