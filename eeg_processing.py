"""
EEG Signal Processing and Feature Extraction Module
===================================================
Handles EDF signal ingestion, bandpass filtering, epoch segmentation,
signal-quality checks, spectral power estimation, entropy, Hjorth parameters,
and Insomnia model inference.
"""

import os
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly, welch
from scipy.stats import entropy
import joblib

# Compatible trapezoid integration for numpy 1.x and 2.x
def _trapz(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    elif hasattr(np, "trapz"):
        return np.trapz(y, x)
    else:
        from scipy.integrate import trapezoid
        return trapezoid(y, x)


def extract_epoch_features(epoch: np.ndarray, fs: int = 128) -> dict:
    """
    Extracts 18 spectral and morphological EEG features from a single epoch:
      - 5 absolute band powers (Delta, Theta, Alpha, Sigma, Beta)
      - 5 relative band powers
      - 4 spectral band power ratios
      - Spectral entropy
      - 3 Hjorth parameters (Activity, Mobility, Complexity)
    """
    bands = {
        "delta": (0.5, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "sigma": (13.0, 16.0),
        "beta": (16.0, 30.0)
    }

    # Welch Power Spectral Density
    nperseg = min(1024, len(epoch))
    noverlap = 512 if len(epoch) > 512 else len(epoch) // 2
    frequencies, psd = welch(
        epoch,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    # Restrict to 0.5 - 30 Hz
    freq_mask = (frequencies >= 0.5) & (frequencies <= 30.0)
    frequencies = frequencies[freq_mask]
    psd = psd[freq_mask]

    total_power = _trapz(psd, frequencies)
    total_power = max(float(total_power), 1e-12)

    features = {}
    band_powers = {}

    # Band powers (absolute & relative)
    for band, (low, high) in bands.items():
        mask = (frequencies >= low) & (frequencies < high)
        if np.any(mask):
            power = float(_trapz(psd[mask], frequencies[mask]))
        else:
            power = 1e-12
        power = max(power, 1e-12)
        band_powers[band] = power
        features[f"{band}_power"] = power
        features[f"{band}_relative"] = power / total_power

    # Band power ratios
    features["delta_theta_ratio"] = band_powers["delta"] / (band_powers["theta"] + 1e-12)
    features["theta_alpha_ratio"] = band_powers["theta"] / (band_powers["alpha"] + 1e-12)
    features["delta_alpha_ratio"] = band_powers["delta"] / (band_powers["alpha"] + 1e-12)
    features["theta_beta_ratio"] = band_powers["theta"] / (band_powers["beta"] + 1e-12)

    # Spectral Entropy
    normalized_psd = psd / (np.sum(psd) + 1e-12)
    features["spectral_entropy"] = float(entropy(normalized_psd))

    # Hjorth Parameters
    activity = float(np.var(epoch))
    d1 = np.diff(epoch)
    d2 = np.diff(d1)

    var_d1 = float(np.var(d1))
    var_d2 = float(np.var(d2))

    mobility = np.sqrt(var_d1 / activity) if activity > 0 else 0.0
    complexity = (
        (np.sqrt(var_d2 / var_d1) / mobility)
        if (var_d1 > 0 and mobility > 0)
        else 0.0
    )

    features["hjorth_activity"] = activity
    features["hjorth_mobility"] = float(mobility)
    features["hjorth_complexity"] = float(complexity)

    return features


def preprocess_eeg_file(
    edf_path: str,
    channel: str = "C4A1",
    target_fs: int = 128,
    epoch_duration_sec: int = 30,
    max_amplitude_uv: float = 500e-6,
    max_std_uv: float = 200e-6
):
    """
    Loads an EDF recording, extracts the specified channel, resamples to target_fs,
    filters with a 0.5-45 Hz Butterworth bandpass filter, segments into 30s epochs,
    and applies quality assurance filters.
    """
    import mne

    if not os.path.exists(edf_path):
        raise FileNotFoundError(f"EDF file not found at: {edf_path}")

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)

    try:
        if channel not in raw.ch_names:
            raise ValueError(
                f"Required EEG channel '{channel}' was not found in {os.path.basename(edf_path)}. "
                f"Available channels: {raw.ch_names}"
            )
        original_fs = raw.info["sfreq"]
        signal = raw.get_data(picks=[channel])[0].astype(np.float64)
    finally:
        raw.close()

    # Clean non-finite samples
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

    # Resample if needed
    if int(original_fs) != target_fs:
        ratio = Fraction(target_fs / original_fs).limit_denominator()
        signal = resample_poly(signal, ratio.numerator, ratio.denominator)

    # 4th-order Butterworth bandpass filter: 0.5 – 45.0 Hz
    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=target_fs, output="sos")
    processed_signal = sosfiltfilt(sos, signal)

    # Epoching (30-second non-overlapping windows)
    epoch_length = epoch_duration_sec * target_fs
    total_epochs = len(processed_signal) // epoch_length

    if total_epochs == 0:
        raise ValueError("EDF recording is too short for 30-second epoch analysis.")

    epochs = processed_signal[:total_epochs * epoch_length].reshape(
        total_epochs, epoch_length
    )

    # Signal quality rejection
    good_epochs = []
    for epoch in epochs:
        if (
            np.all(np.isfinite(epoch))
            and np.max(np.abs(epoch)) <= max_amplitude_uv
            and np.std(epoch) <= max_std_uv
        ):
            good_epochs.append(epoch)

    if len(good_epochs) == 0:
        raise ValueError("No EEG epochs passed the signal-quality checks (amplitude/std threshold).")

    return np.asarray(good_epochs), total_epochs


def extract_features_from_epochs(good_epochs: np.ndarray, fs: int = 128) -> pd.DataFrame:
    """
    Extracts 18 spectral/temporal features from each accepted epoch.
    """
    rows = [extract_epoch_features(epoch, fs=fs) for epoch in good_epochs]
    return pd.DataFrame(rows)


def analyze_eeg_file(edf_path: str, model_path: str) -> dict:
    """
    Full inference pipeline for an EDF file:
    1. Preprocesses and epochs EEG signal.
    2. Extracts 18 spectral & Hjorth features per epoch.
    3. Runs Insomnia classifier inference on each epoch.
    4. Computes recording-level prediction and summary statistics.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Insomnia model not found at: {model_path}")

    insomnia_model = joblib.load(model_path)
    good_epochs, total_epochs = preprocess_eeg_file(edf_path)

    features_df = extract_features_from_epochs(good_epochs)

    # Align feature columns with model expectations
    if hasattr(insomnia_model, "feature_names_in_"):
        expected = list(insomnia_model.feature_names_in_)
        missing = [c for c in expected if c not in features_df.columns]
        if missing:
            raise ValueError(f"Missing EEG features required by model: {missing}")
        features_df = features_df[expected]

    if not np.isfinite(features_df.to_numpy()).all():
        raise ValueError("Non-finite values encountered in extracted EEG features.")

    epoch_predictions = insomnia_model.predict(features_df)
    epoch_probabilities = insomnia_model.predict_proba(features_df)

    classes = list(insomnia_model.classes_)
    if 1 not in classes:
        raise ValueError("Insomnia class label (1) not found in model classes.")

    insomnia_class_idx = classes.index(1)
    insomnia_probs = epoch_probabilities[:, insomnia_class_idx]
    average_prob = float(np.mean(insomnia_probs))

    recording_prediction = "Insomnia" if average_prob >= 0.5 else "Normal"
    accepted_epochs = int(len(good_epochs))
    rejected_epochs = int(total_epochs - accepted_epochs)
    insomnia_epochs = int(np.sum(epoch_predictions == 1))
    normal_epochs = int(np.sum(epoch_predictions == 0))

    return {
        "prediction": recording_prediction,
        "probability": average_prob,
        "total_epochs": total_epochs,
        "accepted_epochs": accepted_epochs,
        "rejected_epochs": rejected_epochs,
        "insomnia_epochs": insomnia_epochs,
        "normal_epochs": normal_epochs,
        "features_df": features_df,
        "epoch_probabilities": insomnia_probs
    }
