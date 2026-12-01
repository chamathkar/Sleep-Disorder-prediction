import os
import tempfile
import shutil

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import mne
import wfdb

from scipy.signal import butter, sosfiltfilt, resample_poly, welch
from scipy.stats import entropy


# ============================================================
# 1. PAGE CONFIGURATION AND PATHS
# ============================================================

st.set_page_config(
    page_title="Sleep Disorder Screening System",
    page_icon="🌙",
    layout="centered"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = os.path.join(APP_DIR, "models", "original")
SAMPLE_EEG_DIR = os.path.join(APP_DIR, "data", "eeg_samples")
INSOMNIA_MODEL_PATH = os.path.join(APP_DIR, "models", "dl_model", "insomnia_model.pkl")
APNEA_MODEL_PATH = os.path.join(APP_DIR, "models", "dl_model", "best_clean_apnea_cnn_fold_2.keras")
APNEA_WEIGHTS_PATH = os.path.join(APP_DIR, "models", "dl_model", "apnea_cnn_weights.npz")

APNEA_SAMPLES = {
    "Apnea Sample 1 (a01)": os.path.join(APP_DIR, "data", "apnea_samples", "sample_1", "a01"),
    "Apnea Sample 2 (a12)": os.path.join(APP_DIR, "data", "apnea_samples", "sample_2", "a12"),
    "Normal Sample (a02)": os.path.join(APP_DIR, "data", "apnea_samples", "sample_normal", "a02"),
}

EEG_SAMPLES = {
    "Sample 1 (Insomnia)": "insomnia_patient_01.edf",
    "Sample 2 (Insomnia)": "insomnia_patient_02.edf",
    "Sample 3 (Normal)": "normal_patient_01.edf"
}


# ============================================================
# 2. NUMPY 1D CNN INFERENCE ENGINE (Zero-TF Fallback)
# ============================================================

def trapz_compat(y, x):
    """NumPy 1.x & 2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    if hasattr(np, "trapz"):
        return np.trapz(y, x)
    from scipy.integrate import trapezoid
    return trapezoid(y, x)


class NumPyApneaCNN:
    """High-performance vectorized NumPy 1D CNN matching Keras architecture."""

    def __init__(self, weights_path):
        self.weights = np.load(weights_path)
        self.input_shape = (None, 6000, 1)

    @staticmethod
    def _conv1d_same(x, kernel, bias=None):
        K = kernel.shape[0]
        pad_left = (K - 1) // 2
        pad_right = (K - 1) - pad_left
        x_padded = np.pad(x, ((0, 0), (pad_left, pad_right), (0, 0)), mode="constant")
        windows = np.lib.stride_tricks.sliding_window_view(x_padded, K, axis=1)
        out = np.tensordot(windows, kernel, axes=([3, 2], [0, 1]))
        if bias is not None:
            out += bias
        return out

    @staticmethod
    def _batch_norm(x, gamma, beta, moving_mean, moving_var, epsilon=1e-3):
        return (x - moving_mean) / np.sqrt(moving_var + epsilon) * gamma + beta

    @staticmethod
    def _max_pool1d(x, pool_size=2):
        N, L, C = x.shape
        new_L = L // pool_size
        return x[:, :new_L * pool_size, :].reshape(N, new_L, pool_size, C).max(axis=2)

    def _predict_batch(self, X_batch):
        # Block 1
        x = self._conv1d_same(X_batch, self.weights["layer_0_conv1d_0"])
        x = self._batch_norm(
            x,
            self.weights["layer_1_batch_normalization_0"],
            self.weights["layer_1_batch_normalization_1"],
            self.weights["layer_1_batch_normalization_2"],
            self.weights["layer_1_batch_normalization_3"]
        )
        x = np.maximum(x, 0)
        x = self._max_pool1d(x, 2)

        # Block 2
        x = self._conv1d_same(x, self.weights["layer_4_conv1d_1_0"])
        x = self._batch_norm(
            x,
            self.weights["layer_5_batch_normalization_1_0"],
            self.weights["layer_5_batch_normalization_1_1"],
            self.weights["layer_5_batch_normalization_1_2"],
            self.weights["layer_5_batch_normalization_1_3"]
        )
        x = np.maximum(x, 0)
        x = self._max_pool1d(x, 2)

        # Block 3
        x = self._conv1d_same(x, self.weights["layer_8_conv1d_2_0"])
        x = self._batch_norm(
            x,
            self.weights["layer_9_batch_normalization_2_0"],
            self.weights["layer_9_batch_normalization_2_1"],
            self.weights["layer_9_batch_normalization_2_2"],
            self.weights["layer_9_batch_normalization_2_3"]
        )
        x = np.maximum(x, 0)
        x = self._max_pool1d(x, 2)

        # Global Average Pooling
        x = np.mean(x, axis=1)

        # Dense Block
        x = np.dot(x, self.weights["layer_13_dense_0"]) + self.weights["layer_13_dense_1"]
        x = np.maximum(x, 0)

        x = np.dot(x, self.weights["layer_15_dense_1_0"]) + self.weights["layer_15_dense_1_1"]
        x = np.maximum(x, 0)

        x = np.dot(x, self.weights["layer_17_dense_2_0"]) + self.weights["layer_17_dense_2_1"]
        probabilities = 1.0 / (1.0 + np.exp(-x))
        return probabilities

    def predict(self, X, batch_size=64, verbose=0):
        N = len(X)
        outputs = []
        for i in range(0, N, batch_size):
            outputs.append(self._predict_batch(X[i:i + batch_size]))
        return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 1), dtype=np.float32)


# ============================================================
# 3. MODEL LOADERS
# ============================================================

@st.cache_resource
def load_lifestyle_models():
    model = joblib.load(os.path.join(BASE_DIR, "svm.joblib"))
    preprocessor = joblib.load(os.path.join(BASE_DIR, "preprocessor.joblib"))
    encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.joblib"))
    return model, preprocessor, encoder


@st.cache_resource
def load_insomnia_model():
    return joblib.load(INSOMNIA_MODEL_PATH)


@st.cache_resource
def load_apnea_model():
    # Attempt loading via TensorFlow if available
    try:
        import tensorflow as tf
        if os.path.exists(APNEA_MODEL_PATH):
            return tf.keras.models.load_model(APNEA_MODEL_PATH, compile=False)
    except Exception:
        pass

    # Seamless zero-dependency NumPy CNN fallback
    if os.path.exists(APNEA_WEIGHTS_PATH):
        return NumPyApneaCNN(APNEA_WEIGHTS_PATH)

    raise FileNotFoundError(
        f"Sleep Apnea model could not be found at:\n- {APNEA_MODEL_PATH}\n- {APNEA_WEIGHTS_PATH}"
    )


model, preprocessor, encoder = load_lifestyle_models()


# ============================================================
# 4. SESSION STATE INITIALIZATION
# ============================================================

defaults = {
    "page": "lifestyle",
    "lifestyle_result": None,
    "selected_edf": None,
    "selected_apnea_record": None,
    "eeg_results": None,
    "apnea_results": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 5. LIFESTYLE BENCHMARK TEST SAMPLES
# ============================================================

sample_people = [
    {
        "Person": "Sample 1 (Healthy Normal)",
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
        "Daily Steps": 8000
    },
    {
        "Person": "Sample 2 (Insomnia Profile)",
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
        "Daily Steps": 6000
    },
    {
        "Person": "Sample 3 (Sleep Apnea Profile)",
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
        "Daily Steps": 7000
    }
]

FEATURES = [
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Blood Pressure",
    "Heart Rate",
    "Daily Steps"
]


def load_sample(index):
    sample = sample_people[index]
    for feature in FEATURES:
        st.session_state[feature] = sample[feature]
    st.session_state.lifestyle_result = None
    st.session_state.eeg_results = None
    st.session_state.apnea_results = None


# ============================================================
# 6. INSOMNIA EEG FEATURE EXTRACTION
# ============================================================

def extract_epoch_features(epoch, fs=128):
    bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "sigma": (13, 16),
        "beta": (16, 30)
    }

    frequencies, psd = welch(
        epoch,
        fs=fs,
        nperseg=min(1024, len(epoch)),
        noverlap=512
    )

    freq_mask = (frequencies >= 0.5) & (frequencies <= 30)
    frequencies = frequencies[freq_mask]
    psd = psd[freq_mask]

    total_power = trapz_compat(psd, frequencies)
    if total_power <= 0:
        total_power = 1e-12

    features = {}
    band_powers = {}

    for band, (low, high) in bands.items():
        mask = (frequencies >= low) & (frequencies < high)
        power = trapz_compat(psd[mask], frequencies[mask])
        band_powers[band] = power
        features[f"{band}_power"] = power
        features[f"{band}_relative"] = power / total_power

    features["delta_theta_ratio"] = band_powers["delta"] / (band_powers["theta"] + 1e-12)
    features["theta_alpha_ratio"] = band_powers["theta"] / (band_powers["alpha"] + 1e-12)
    features["delta_alpha_ratio"] = band_powers["delta"] / (band_powers["alpha"] + 1e-12)
    features["theta_beta_ratio"] = band_powers["theta"] / (band_powers["beta"] + 1e-12)

    normalized_psd = psd / (np.sum(psd) + 1e-12)
    features["spectral_entropy"] = entropy(normalized_psd)

    activity = np.var(epoch)
    d1 = np.diff(epoch)
    d2 = np.diff(d1)
    var_d1 = np.var(d1)
    var_d2 = np.var(d2)

    mobility = np.sqrt(var_d1 / activity) if activity > 0 else 0
    complexity = np.sqrt(var_d2 / var_d1) / mobility if var_d1 > 0 and mobility > 0 else 0

    features["hjorth_activity"] = activity
    features["hjorth_mobility"] = mobility
    features["hjorth_complexity"] = complexity

    return features


def analyze_eeg(edf_path):
    insomnia_model = load_insomnia_model()

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    if "C4A1" not in raw.ch_names:
        raw.close()
        raise ValueError("Required EEG channel 'C4A1' was not found in recording.")

    original_fs = int(raw.info["sfreq"])
    signal = raw.get_data(picks=["C4A1"])[0].astype(np.float64)
    raw.close()

    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

    if original_fs != 128:
        signal = resample_poly(signal, 128, original_fs)

    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=128, output="sos")
    processed_signal = sosfiltfilt(sos, signal)

    epoch_length = 30 * 128
    total_epochs = len(processed_signal) // epoch_length
    if total_epochs == 0:
        raise ValueError("EDF recording is too short for 30-second epoch analysis.")

    epochs = processed_signal[:total_epochs * epoch_length].reshape(total_epochs, epoch_length)

    good_epochs = [
        epoch for epoch in epochs
        if np.all(np.isfinite(epoch)) and np.max(np.abs(epoch)) <= 500e-6 and np.std(epoch) <= 200e-6
    ]

    if len(good_epochs) == 0:
        raise ValueError("No EEG epochs passed the artifact-rejection signal quality checks.")

    good_epochs = np.asarray(good_epochs)
    feature_rows = [extract_epoch_features(ep) for ep in good_epochs]
    edf_features = pd.DataFrame(feature_rows)

    required_features = list(insomnia_model.feature_names_in_)
    missing = [f for f in required_features if f not in edf_features.columns]
    if missing:
        raise ValueError(f"Missing required EEG features: {missing}")

    edf_features = edf_features[required_features]
    if not np.isfinite(edf_features.to_numpy()).all():
        raise ValueError("Non-finite values found in extracted EEG features.")

    epoch_predictions = insomnia_model.predict(edf_features)
    epoch_probabilities = insomnia_model.predict_proba(edf_features)

    insomnia_class_index = list(insomnia_model.classes_).index(1)
    insomnia_probabilities = epoch_probabilities[:, insomnia_class_index]
    average_probability = float(np.mean(insomnia_probabilities))

    recording_prediction = "Insomnia" if average_probability >= 0.5 else "Normal"

    return {
        "prediction": recording_prediction,
        "probability": average_probability,
        "total_epochs": total_epochs,
        "accepted_epochs": len(good_epochs),
        "rejected_epochs": total_epochs - len(good_epochs),
        "insomnia_epochs": int(np.sum(epoch_predictions == 1)),
        "normal_epochs": int(np.sum(epoch_predictions == 0))
    }


# ============================================================
# 7. SLEEP APNEA ECG ANALYSIS
# ============================================================

def analyze_apnea(record_path):
    apnea_model = load_apnea_model()
    expected_shape = apnea_model.input_shape

    if len(expected_shape) != 3 or expected_shape[1] != 6000 or expected_shape[2] != 1:
        raise ValueError(f"Unexpected apnea model input shape: {expected_shape}")

    signal, fields = wfdb.rdsamp(record_path)
    if signal.ndim != 2 or signal.shape[1] < 1:
        raise ValueError("No ECG channel found in this WFDB record.")

    fs = int(fields["fs"])
    if fs != 100:
        raise ValueError(f"Expected ECG sampling rate 100 Hz, received {fs} Hz.")

    ecg = signal[:, 0].astype(np.float32)

    annotations = wfdb.rdann(record_path, "apn")
    if len(annotations.sample) == 0:
        raise ValueError("No apnea annotations found in this WFDB recording.")

    sos = butter(4, [0.5, 40], btype="bandpass", fs=100, output="sos")
    filtered_ecg = sosfiltfilt(sos, ecg)

    segment_length = 6000
    segments = []
    actual_labels = []

    for sample, symbol in zip(annotations.sample, annotations.symbol):
        if symbol not in ["A", "N"]:
            continue

        start = int(sample)
        end = start + segment_length
        if start < 0 or end > len(filtered_ecg):
            continue

        segment = filtered_ecg[start:end].astype(np.float32)
        if not np.all(np.isfinite(segment)):
            continue

        std = np.std(segment)
        segment = (segment - np.mean(segment)) / (std + 1e-8)
        segments.append(segment)
        actual_labels.append(1 if symbol == "A" else 0)

    if len(segments) == 0:
        raise ValueError("No valid 60-second ECG segments found in recording.")

    X = np.asarray(segments, dtype=np.float32)[..., np.newaxis]
    y_true = np.asarray(actual_labels, dtype=int)

    probabilities = apnea_model.predict(X, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)

    tp = int(np.sum((predictions == 1) & (y_true == 1)))
    tn = int(np.sum((predictions == 0) & (y_true == 0)))
    fp = int(np.sum((predictions == 1) & (y_true == 0)))
    fn = int(np.sum((predictions == 0) & (y_true == 1)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "total_segments": len(segments),
        "apnea_segments": int(np.sum(predictions == 1)),
        "normal_segments": int(np.sum(predictions == 0)),
        "average_probability": float(np.mean(probabilities)),
        "actual_apnea": int(np.sum(y_true == 1)),
        "actual_normal": int(np.sum(y_true == 0)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


# ============================================================
# 8. PAGE 1: LIFESTYLE SCREENING
# ============================================================

if st.session_state.page == "lifestyle":
    st.title("🌙 Sleep Disorder Screening")
    st.write("Enter lifestyle and health measurements to predict the sleep disorder risk profile.")
    st.caption("🔬 Research Prototype — Not intended for clinical diagnostic use.")

    st.subheader("⚡ Quick Benchmark Samples")
    st.caption("Click any sample to populate fields with validated clinical profiles:")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.button("Sample 1 (Normal)", on_click=load_sample, args=(0,), use_container_width=True)
    with col2:
        st.button("Sample 2 (Insomnia)", on_click=load_sample, args=(1,), use_container_width=True)
    with col3:
        st.button("Sample 3 (Sleep Apnea)", on_click=load_sample, args=(2,), use_container_width=True)

    st.divider()

    with st.form("sleep_form"):
        st.subheader("👤 Personal Information")
        gender = st.selectbox("Gender", ["Male", "Female"], key="Gender")
        age = st.number_input("Age", 27, 59, 31, key="Age")
        occupation = st.selectbox(
            "Occupation",
            [
                "Accountant", "Doctor", "Engineer", "Lawyer", "Manager",
                "Nurse", "Sales Representative", "Salesperson", "Scientist",
                "Software Engineer", "Teacher"
            ],
            key="Occupation"
        )

        st.subheader("🛌 Sleep Characteristics")
        sleep_duration = st.number_input("Sleep Duration (hours)", 5.8, 8.5, 7.0, step=0.1, key="Sleep Duration")
        sleep_quality = st.slider("Quality of Sleep (1-10)", 4, 9, 7, key="Quality of Sleep")
        physical_activity = st.slider("Physical Activity Level (min/day)", 30, 90, 60, key="Physical Activity Level")
        stress_level = st.slider("Stress Level (1-10)", 3, 8, 5, key="Stress Level")

        st.subheader("❤️ Health & Cardiovascular Metrics")
        bmi = st.selectbox("BMI Category", ["Normal", "Normal Weight", "Overweight", "Obese"], key="BMI Category")
        blood_pressure = st.selectbox(
            "Blood Pressure (Systolic/Diastolic)",
            [
                "115/75", "115/78", "117/76", "118/75", "118/76", "119/77",
                "120/80", "121/79", "122/80", "125/80", "125/82", "126/83",
                "128/84", "128/85", "129/84", "130/85", "130/86", "131/86",
                "132/87", "135/88", "135/90", "139/91", "140/90", "140/95",
                "142/92"
            ],
            key="Blood Pressure"
        )
        heart_rate = st.number_input("Heart Rate (bpm)", 65, 86, 70, key="Heart Rate")
        daily_steps = st.number_input("Daily Steps", 3000, 10000, 8000, step=500, key="Daily Steps")

        submitted = st.form_submit_button("🔍 Predict Sleep Disorder", use_container_width=True)

    # Perform inference only on form submission
    if submitted:
        input_data = pd.DataFrame(
            [{
                "Gender": gender,
                "Age": age,
                "Occupation": occupation,
                "Sleep Duration": sleep_duration,
                "Quality of Sleep": sleep_quality,
                "Physical Activity Level": physical_activity,
                "Stress Level": stress_level,
                "BMI Category": bmi,
                "Blood Pressure": blood_pressure,
                "Heart Rate": heart_rate,
                "Daily Steps": daily_steps
            }],
            columns=FEATURES
        )

        try:
            transformed = preprocessor.transform(input_data)
            prediction = model.predict(transformed)
            result = encoder.inverse_transform(prediction)[0]

            st.session_state.lifestyle_result = str(result)
            st.session_state.eeg_results = None
            st.session_state.apnea_results = None
            st.session_state.selected_edf = None
            st.session_state.selected_apnea_record = None

        except Exception as e:
            st.session_state.lifestyle_result = None
            st.error(f"Lifestyle prediction failed: {e}")

    # Display result and dedicated transition buttons
    if st.session_state.lifestyle_result is not None:
        result = st.session_state.lifestyle_result
        st.divider()
        st.subheader("📋 Lifestyle Screening Outcome")

        if result == "Insomnia":
            st.warning("⚠️ **Prediction: Insomnia detected from lifestyle markers.**")
            st.info("To verify this prediction using physiological brain activity, proceed to EEG signal analysis:")

            # Stage 2 navigation button
            if st.button("🧠 Analyse the EEG signals", use_container_width=True, type="primary"):
                st.session_state.page = "insomnia"
                st.session_state.selected_edf = None
                st.session_state.eeg_results = None
                st.rerun()

        elif result == "Sleep Apnea":
            st.warning("⚠️ **Prediction: Sleep Apnea detected from lifestyle markers.**")
            st.info("To verify respiratory cessation events using cardiac activity, proceed to ECG signal analysis:")

            # Stage 3 navigation button
            if st.button("❤️ Analyse the ECG signals", use_container_width=True, type="primary"):
                st.session_state.page = "apnea"
                st.session_state.selected_apnea_record = None
                st.session_state.apnea_results = None
                st.rerun()

        else:
            st.success("✅ **Prediction: No Sleep Disorder (Normal Profile).**")
            st.write("All lifestyle, sleep, and cardiovascular parameters are within optimal ranges.")


# ============================================================
# 9. PAGE 2: INSOMNIA EEG ANALYSIS
# ============================================================

elif st.session_state.page == "insomnia":
    st.title("🧠 Insomnia EEG Signal Analysis")
    st.write("Stage 2 physiological validation: Analyze polysomnography C4-A1 EEG recordings using spectral and Hjorth dynamics.")
    st.caption("Triggered by Stage 1 prediction: Insomnia")

    st.divider()

    if st.button("← Back to Lifestyle Screening"):
        st.session_state.page = "lifestyle"
        st.session_state.selected_edf = None
        st.session_state.eeg_results = None
        st.rerun()

    st.subheader("Select Benchmark EEG Sample")
    col1, col2, col3 = st.columns(3)
    for (sample_name, filename), col in zip(EEG_SAMPLES.items(), [col1, col2, col3]):
        with col:
            st.button(
                sample_name,
                key=f"eeg_{sample_name}",
                use_container_width=True,
                on_click=lambda f=filename: st.session_state.update(selected_edf=f, eeg_results=None)
            )

    if st.session_state.selected_edf:
        st.success(f"Selected recording: **{st.session_state.selected_edf}**")

    st.divider()
    st.subheader("Or Upload Patient EDF Recording")
    uploaded_file = st.file_uploader("Upload .edf recording (C4-A1 channel required)", type=["edf"], key="insomnia_upload")

    has_sample = st.session_state.selected_edf is not None
    has_upload = uploaded_file is not None

    if st.button("▶️ Run Insomnia EEG Analysis", use_container_width=True, disabled=not (has_sample or has_upload)):
        temp_path = None
        try:
            if has_upload:
                with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name
                edf_path = temp_path
            else:
                edf_path = os.path.join(SAMPLE_EEG_DIR, st.session_state.selected_edf)

            if not os.path.exists(edf_path):
                raise FileNotFoundError(f"EDF file not found: {edf_path}")

            with st.spinner("Filtering 0.5–45 Hz, segmenting 30s epochs, extracting 18 features, and running ML model..."):
                results = analyze_eeg(edf_path)

            st.session_state.eeg_results = results
            st.success("EEG Analysis Complete!")

        except Exception as e:
            st.error(f"EEG analysis failed: {e}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # Display EEG Results
    if st.session_state.eeg_results is not None:
        results = st.session_state.eeg_results
        st.divider()
        st.subheader("📊 Diagnostic Summary")

        prob_pct = results["probability"] * 100
        st.metric("Mean Insomnia Probability", f"{prob_pct:.2f}%")
        st.progress(float(np.clip(results["probability"], 0, 1)))

        st.subheader("Epoch Statistics")
        c1, c2 = st.columns(2)
        c1.metric("Total 30s Epochs", results["total_epochs"])
        c2.metric("Accepted Clean Epochs", results["accepted_epochs"])
        c1.metric("Insomnia Classified Epochs", results["insomnia_epochs"])
        c2.metric("Normal Classified Epochs", results["normal_epochs"])

        if results["prediction"] == "Insomnia":
            st.warning("⚠️ **Insomnia Pattern Detected** in this EEG recording.")

            st.divider()
            st.subheader("🏥 Clinical Recommendations")
            st.markdown("""
            Based on the EEG signal analysis, insomnia patterns were detected across multiple
            sleep epochs. The following clinical recommendations are advised:

            **Sleep Hygiene & Behavioural Adjustments**
            - Maintain a **strict, consistent sleep and wake schedule** — even on weekends.
              Irregular schedules disrupt the circadian rhythm and reinforce insomnia.
            - Target a **7–9 hour sleep window** per night. Avoid spending excessive time in
              bed when not sleepy, as this weakens the brain's sleep drive.
            - **Get out of bed if unable to sleep within 20 minutes** — engage in a quiet,
              non-stimulating activity (e.g., reading under dim light) and return only when drowsy.
              This technique is a core component of Cognitive Behavioural Therapy for Insomnia (CBT-I).

            **Pre-Sleep Routine**
            - **Avoid caffeine** (coffee, tea, energy drinks, chocolate) after 2:00 PM —
              caffeine has a half-life of ~5–7 hours and significantly delays sleep onset.
            - **Eliminate alcohol** as a sleep aid; although alcohol induces drowsiness, it
              severely fragments sleep architecture in the second half of the night.
            - **Restrict blue light** from screens (phones, tablets, laptops, TVs) at least
              60–90 minutes before bedtime — blue light suppresses melatonin secretion.
            - Establish a calming **wind-down routine**: warm shower, light stretching, reading,
              or mindfulness meditation 30–60 minutes before bed.
            - **Avoid heavy meals** within 3 hours of bedtime; a small light snack is acceptable.

            **Sleep Environment**
            - Keep the bedroom **cool** (18–20°C / 65–68°F), **dark** (blackout curtains),
              and **quiet** (use earplugs or white noise if needed).
            - Reserve the bed **exclusively for sleep** — avoid working, watching TV, or
              using your phone in bed to strengthen the bed-sleep association.
            - Consider a **weighted blanket** (7–12% of body weight) — shown to reduce
              arousal and anxiety in insomnia patients.

            **Cognitive & Psychological Interventions**
            - **Cognitive Behavioural Therapy for Insomnia (CBT-I)** is the gold-standard,
              first-line treatment — more effective long-term than sleep medications with
              no dependency risk. Seek a qualified CBT-I therapist or accredited online programmes.
            - Practice **relaxation techniques**: progressive muscle relaxation (PMR),
              diaphragmatic breathing (4-7-8 breathing), or guided body scan meditation.
            - **Stimulus control therapy**: associate the bedroom only with sleep and sex;
              avoid clock-watching during the night.

            **Medical & Pharmacological Consultation**
            - Discuss **short-term sleep medications** (e.g., melatonin receptor agonists,
              low-dose sedating antidepressants) with your doctor if behavioural strategies
              alone are insufficient. Avoid long-term benzodiazepine use due to dependency risk.
            - Rule out **comorbid conditions** that commonly co-occur with insomnia:
              depression, anxiety disorders, restless legs syndrome (RLS), chronic pain, or thyroid dysfunction.
            - A **sleep diary** (tracking bed/wake times, sleep quality, daytime symptoms for
              2 weeks) is valuable for a physician to assess the severity and pattern of insomnia.
            """)

            st.info(
                "⚕️ **Important**: This analysis is a research-grade prototype intended to assist "
                "clinical screening. It is not a substitute for a formal medical diagnosis. "
                "Please consult a qualified sleep medicine specialist or psychiatrist for a "
                "comprehensive evaluation and personalised treatment plan."
            )

        else:
            st.success("✅ **Normal Healthy Sleep Architecture** detected in this EEG recording.")
            st.info("No insomnia pattern was identified. Continue maintaining healthy sleep habits and monitor for any changes in sleep quality.")


# ============================================================
# 10. PAGE 3: SLEEP APNEA ECG ANALYSIS
# ============================================================

elif st.session_state.page == "apnea":
    st.title("❤️ Sleep Apnea ECG Signal Analysis")
    st.write("Stage 3 physiological validation: Analyze PhysioNet Apnea-ECG WFDB recordings using 1D Deep Convolutional Neural Networks.")
    st.caption("Triggered by Stage 1 prediction: Sleep Apnea")

    st.divider()

    if st.button("← Back to Lifestyle Screening"):
        st.session_state.page = "lifestyle"
        st.session_state.selected_apnea_record = None
        st.session_state.apnea_results = None
        st.rerun()

    st.subheader("Select Benchmark ECG Record")
    col1, col2, col3 = st.columns(3)
    for (sample_name, record_path), col in zip(APNEA_SAMPLES.items(), [col1, col2, col3]):
        with col:
            st.button(
                sample_name,
                key=f"apnea_{sample_name}",
                use_container_width=True,
                on_click=lambda p=record_path: st.session_state.update(selected_apnea_record=p, apnea_results=None)
            )

    if st.session_state.selected_apnea_record:
        st.success(f"Selected record: **{os.path.basename(st.session_state.selected_apnea_record)}**")

    st.divider()
    st.subheader("Or Upload Custom WFDB Recording")
    st.caption("Upload the matching `.dat`, `.hea`, and `.apn` files for your recording:")

    uploaded_files = st.file_uploader(
        "Upload WFDB Triplet",
        type=["dat", "hea", "apn"],
        accept_multiple_files=True,
        key="apnea_upload"
    )

    upload_ready = False
    if uploaded_files:
        extensions = {os.path.splitext(f.name)[1].lower() for f in uploaded_files}
        stems = {os.path.splitext(f.name)[0] for f in uploaded_files}
        upload_ready = (len(uploaded_files) == 3 and extensions == {".dat", ".hea", ".apn"} and len(stems) == 1)

        if upload_ready:
            st.success("Matching .dat, .hea, and .apn files uploaded successfully.")
        else:
            st.warning("Please upload exactly 3 matching files: `<record>.dat`, `<record>.hea`, and `<record>.apn`.")

    has_sample = st.session_state.selected_apnea_record is not None

    if st.button("▶️ Run Sleep Apnea ECG Analysis", use_container_width=True, disabled=not (has_sample or upload_ready)):
        temp_dir = None
        try:
            if upload_ready:
                temp_dir = tempfile.mkdtemp()
                for uf in uploaded_files:
                    with open(os.path.join(temp_dir, uf.name), "wb") as f:
                        f.write(uf.getvalue())

                hea_file = next(f for f in uploaded_files if f.name.lower().endswith(".hea"))
                record_name = os.path.splitext(hea_file.name)[0]
                record_path = os.path.join(temp_dir, record_name)
            else:
                record_path = st.session_state.selected_apnea_record

            for ext in [".dat", ".hea", ".apn"]:
                if not os.path.exists(record_path + ext):
                    raise FileNotFoundError(f"Missing required WFDB file: {record_path + ext}")

            with st.spinner("Filtering 0.5–40 Hz ECG, segmenting 60s windows, running 1D CNN inference..."):
                results = analyze_apnea(record_path)

            st.session_state.apnea_results = results
            st.success("ECG Analysis Complete!")

        except Exception as e:
            st.error(f"ECG analysis failed: {e}")
        finally:
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)

    # Display Apnea Results
    if st.session_state.apnea_results is not None:
        results = st.session_state.apnea_results
        st.divider()
        st.subheader("📊 Apnea-ECG Deep Learning Evaluation")

        prob_pct = results["average_probability"] * 100
        st.metric("Overall Apnea Probability", f"{prob_pct:.2f}%")
        st.progress(float(np.clip(results["average_probability"], 0, 1)))

        st.subheader("Segment Statistics")
        c1, c2 = st.columns(2)
        c1.metric("Total ECG Segments", results["total_segments"])
        c2.metric("Analysed Segments", results["total_segments"])
        c1.metric("Apnea Classified Segments", results["apnea_segments"])
        c2.metric("Normal Classified Segments", results["normal_segments"])

        apnea_detected = results["apnea_segments"] > results["normal_segments"]

        if apnea_detected:
            st.warning(f"⚠️ **Sleep Apnea Detected**: {results['apnea_segments']} of {results['total_segments']} ECG segments were classified as Apnea events.")

            st.divider()
            st.subheader("🏥 Clinical Recommendations")
            st.markdown("""
            Based on the ECG signal analysis, significant apnea events were detected in this recording.
            The following clinical recommendations are advised:

            **Lifestyle & Positional Adjustments**
            - Sleep on your **side (lateral position)** rather than on your back — this significantly
              reduces airway obstruction in most apnea patients.
            - **Avoid alcohol, sedatives, and sleeping pills** in the evening; these relax throat
              muscles and worsen apnea severity.
            - **Quit smoking** if applicable — smoking inflames and narrows the upper airway.
            - Maintain a **healthy body weight**; even a 10% reduction in weight can substantially
              reduce apnea severity in overweight individuals.

            **Sleep Hygiene**
            - Follow a **consistent sleep schedule** — go to bed and wake up at the same time daily.
            - **Elevate the head of your bed** by 10–15 cm using a wedge pillow or adjustable base.
            - Avoid **heavy meals and caffeine** within 3–4 hours of bedtime.
            - Keep your **sleeping environment cool, dark, and quiet** to promote deeper, restorative sleep.

            **Medical Interventions (Consult a Specialist)**
            - **CPAP Therapy** (Continuous Positive Airway Pressure): The gold-standard treatment
              for moderate-to-severe obstructive sleep apnea — delivers steady air pressure to keep
              the airway open throughout the night.
            - **Oral Appliance Therapy**: Custom-fitted mandibular advancement devices (MAD) are
              effective for mild-to-moderate apnea, repositioning the jaw to keep the airway patent.
            - **ENT Evaluation**: Structural issues such as a deviated septum, enlarged tonsils, or
              adenoids may be contributing factors and can be surgically corrected.
            - **Overnight Polysomnography (PSG)**: A full in-lab sleep study is recommended to
              determine the Apnea-Hypopnea Index (AHI) and confirm diagnosis with precise severity grading.

            **Cardiovascular Risk Management**
            - Untreated sleep apnea significantly elevates risk for **hypertension, arrhythmias,
              heart failure, and stroke**. Routine blood pressure monitoring and ECG check-ups are advised.
            - Report any episodes of **morning headaches, excessive daytime sleepiness, or witnessed
              breathing pauses** to your healthcare provider.
            """)

            st.info(
                "⚕️ **Important**: This analysis is a research-grade prototype intended to assist "
                "clinical screening. It is not a substitute for a formal medical diagnosis. "
                "Please consult a qualified sleep medicine specialist or pulmonologist for a "
                "comprehensive evaluation and treatment plan."
            )

        else:
            st.success(f"✅ **Normal Sleep Pattern**: {results['normal_segments']} of {results['total_segments']} ECG segments were classified as Normal.")
            st.info("No significant apnea events were detected in this recording. Maintain healthy sleep habits and monitor for any new symptoms.")
