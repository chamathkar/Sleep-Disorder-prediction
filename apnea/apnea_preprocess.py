"""
apnea_preprocess.py
===================
Loads PhysioNet Apnea-ECG WFDB recordings, applies bandpass filtering,
extracts annotated 60-second ECG segments, and saves processed arrays.

Steps:
  1. Load each recording's ECG signal (WFDB format)
  2. Apply 4th-order Butterworth bandpass filter (0.5–40 Hz)
  3. Extract 60-second (6000-sample at 100 Hz) segments at annotation points
  4. Skip segments with invalid length or non-finite values
  5. Save to data/apnea_ecg_processed.npz

Expected dataset layout:
    data/apnea_dataset/
        a01.dat, a01.hea, a01.apn   (20 apnea recordings: a01–a20)
        b01.dat, b01.hea, b01.apn   (5 borderline:  b01–b05)
        c01.dat, c01.hea, c01.apn   (10 normal:      c01–c10)

Usage:
    python apnea/apnea_preprocess.py
    python apnea/apnea_preprocess.py --dataset_dir data/apnea_dataset --output_dir data
"""

import os
import argparse
from collections import Counter

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

DEFAULT_DATASET_DIR = os.path.join(PROJECT_DIR, "data", "apnea_dataset")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_DIR, "data")

# ECG signal parameters
FS = 100                        # Sampling frequency (Hz)
SEGMENT_LENGTH = 60 * FS       # 60 seconds × 100 Hz = 6000 samples

# Bandpass filter settings
LOWER_CUTOFF = 0.5              # Hz
UPPER_CUTOFF = 40.0             # Hz
FILTER_ORDER = 4

# 35 PhysioNet Apnea-ECG recordings
RECORDS = (
    [f"a{i:02d}" for i in range(1, 21)] +   # a01–a20 (apnea)
    [f"b{i:02d}" for i in range(1, 6)] +    # b01–b05 (borderline)
    [f"c{i:02d}" for i in range(1, 11)]     # c01–c10 (normal)
)


# ---------------------------------------------------------------------------
# ECG bandpass filter
# ---------------------------------------------------------------------------
def filter_ecg(ecg: np.ndarray, fs: int = FS) -> np.ndarray:
    """Apply 4th-order Butterworth bandpass filter (0.5–40 Hz)."""
    sos = butter(
        FILTER_ORDER,
        [LOWER_CUTOFF, UPPER_CUTOFF],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return sosfiltfilt(sos, ecg)


# ---------------------------------------------------------------------------
# Main preprocessing pipeline
# ---------------------------------------------------------------------------
def preprocess_all_recordings(dataset_dir: str):
    """
    Load, filter, and segment all 35 Apnea-ECG recordings.

    Returns:
        X      (N, 6000)  float32 — ECG segments
        y      (N,)       int32   — 1=Apnea, 0=Normal
        groups (N,)       str     — recording ID per segment
    """
    X_list, y_list, groups_list = [], [], []
    total_labels = Counter()

    missing_records = []

    for record in RECORDS:
        path = os.path.join(dataset_dir, record)

        if not os.path.exists(path + ".dat") or not os.path.exists(path + ".apn"):
            print(f"  [SKIP] Missing files for: {record}")
            missing_records.append(record)
            continue

        # Load ECG signal
        signal, fields = wfdb.rdsamp(path)

        if fields["fs"] != FS:
            raise ValueError(
                f"Unexpected sampling frequency {fields['fs']} in {record} "
                f"(expected {FS} Hz)"
            )

        ecg = signal[:, 0].astype(np.float64)

        # Bandpass filter
        filtered = filter_ecg(ecg, FS)

        # Load apnea annotations
        ann = wfdb.rdann(path, "apn")

        accepted = 0
        skipped_length = 0
        skipped_values = 0

        for sample, symbol in zip(ann.sample, ann.symbol):

            if symbol not in ["A", "N"]:
                continue

            total_labels[symbol] += 1
            start = int(sample)
            end = start + SEGMENT_LENGTH

            # Skip if segment extends beyond recording
            if end > len(filtered):
                skipped_length += 1
                continue

            segment = filtered[start:end]

            # Skip incomplete or corrupt segments
            if len(segment) != SEGMENT_LENGTH or not np.isfinite(segment).all():
                skipped_values += 1
                continue

            X_list.append(segment.astype(np.float32))
            y_list.append(1 if symbol == "A" else 0)
            groups_list.append(record)
            accepted += 1

        print(
            f"  {record}: accepted={accepted}, "
            f"skipped_length={skipped_length}, skipped_values={skipped_values}"
        )

    if missing_records:
        print(f"\n[WARNING] {len(missing_records)} record(s) not found: {missing_records}")

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int32)
    groups = np.asarray(groups_list)

    return X, y, groups, total_labels


# ---------------------------------------------------------------------------
# Save preprocessed data
# ---------------------------------------------------------------------------
def save_processed(X, y, groups, output_dir: str):
    """Save X, y, groups to apnea_ecg_processed.npz."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "apnea_ecg_processed.npz")
    np.savez_compressed(output_path, X=X, y=y, groups=groups)
    print(f"\nSaved: {output_path}")
    print(f"  X shape : {X.shape}")
    print(f"  y shape : {y.shape}")
    print(f"  groups  : {len(np.unique(groups))} unique recordings")
    return output_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess PhysioNet Apnea-ECG recordings"
    )
    parser.add_argument(
        "--dataset_dir",
        default=DEFAULT_DATASET_DIR,
        help="Directory containing .dat/.hea/.apn files",
    )
    parser.add_argument(
        "--output_dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save apnea_ecg_processed.npz",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.dataset_dir):
        print(f"[ERROR] Dataset directory not found: {args.dataset_dir}")
        print("Please place PhysioNet Apnea-ECG (.dat/.hea/.apn) files there.")
        return

    print("=" * 60)
    print("APNEA ECG — PREPROCESSING PIPELINE")
    print("=" * 60)
    print(f"Dataset dir : {args.dataset_dir}")
    print(f"Output dir  : {args.output_dir}")
    print(f"Records     : {len(RECORDS)}")
    print(f"Segment     : {SEGMENT_LENGTH} samples ({SEGMENT_LENGTH // FS}s @ {FS} Hz)")
    print(f"Filter      : {LOWER_CUTOFF}–{UPPER_CUTOFF} Hz Butterworth order {FILTER_ORDER}")
    print()

    X, y, groups, total_labels = preprocess_all_recordings(args.dataset_dir)

    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total segments   : {len(y)}")
    print(f"Normal (0)       : {np.sum(y == 0)}")
    print(f"Apnea  (1)       : {np.sum(y == 1)}")
    print(f"Unique recordings: {len(np.unique(groups))}")
    print(f"Annotation totals: A={total_labels['A']}, N={total_labels['N']}")

    save_processed(X, y, groups, args.output_dir)

    print("\nPREPROCESSING COMPLETE")


if __name__ == "__main__":
    main()
