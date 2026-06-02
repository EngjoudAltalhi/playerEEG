import argparse
import csv
import time
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from brainflow.data_filter import (
    DataFilter,
    DetrendOperations,
    FilterTypes,
    WindowOperations,
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from src.hardware.knight_board_init import KnightBoard


ELECTRODE_NAMES = ["FP2", "F4", "FP1", "F3", "CP4", "P2", "P1", "CP3"]

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

DEFAULT_SERIAL_PORT = "/dev/cu.usbmodemFX2348N1"
FEATURES_CSV = Path("training_recordings/model_features.csv")
MODEL_PATH = Path("training_recordings/focus_model.joblib")

RAIL_THRESHOLD_UV = 300_000
EXTREME_ARTIFACT_UV = 100_000
FLAT_STD_THRESHOLD = 1e-6


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs():
    Path("training_recordings").mkdir(exist_ok=True)
    Path("training_recordings/raw_windows").mkdir(exist_ok=True)
    Path("training_recordings/filtered_windows").mkdir(exist_ok=True)


def append_csv_row(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_window_csv(path: Path, data: np.ndarray, labels: list[str], fs: int):
    """
    data shape = channels x samples
    """
    t = np.arange(data.shape[1]) / fs
    header = ["time_s"] + labels

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for i in range(data.shape[1]):
            writer.writerow([t[i]] + [data[ch, i] for ch in range(data.shape[0])])


def quality_check(raw_exg: np.ndarray):
    if raw_exg.size == 0:
        return False, "empty_window", {}

    if not np.all(np.isfinite(raw_exg)):
        return False, "non_finite_values", {}

    abs_raw = np.abs(raw_exg)
    max_abs = float(np.nanmax(abs_raw))
    worst_flat_index = int(np.nanargmax(abs_raw))
    worst_channel_index, worst_sample_index = np.unravel_index(worst_flat_index, abs_raw.shape)

    std_per_channel = np.nanstd(raw_exg, axis=1)

    stats = {
        "raw_max_abs": max_abs,
        "raw_min": float(np.nanmin(raw_exg)),
        "raw_max": float(np.nanmax(raw_exg)),
        "raw_mean_abs": float(np.nanmean(abs_raw)),
        "raw_std_min": float(np.nanmin(std_per_channel)),
        "raw_std_max": float(np.nanmax(std_per_channel)),
        "worst_channel_index": int(worst_channel_index),
        "worst_sample_index": int(worst_sample_index),
        "worst_channel_name": ELECTRODE_NAMES[worst_channel_index] if worst_channel_index < len(ELECTRODE_NAMES) else str(worst_channel_index),
    }

    if max_abs >= RAIL_THRESHOLD_UV:
        return False, "rail_saturation", stats

    if max_abs >= EXTREME_ARTIFACT_UV:
        print(
            f"QUALITY DEBUG | extreme_artifact | "
            f"worst_channel={stats['worst_channel_name']} "
            f"index={stats['worst_channel_index']} "
            f"sample={stats['worst_sample_index']} "
            f"max_abs={max_abs:.2f}"
        )
        return False, "extreme_artifact", stats

    if stats["raw_std_min"] <= FLAT_STD_THRESHOLD:
        return False, "flatline_channel", stats

    return True, "accepted", stats


def filter_window(raw_exg: np.ndarray, fs: int) -> np.ndarray:
    filtered = raw_exg.astype(float).copy()

    for ch in range(filtered.shape[0]):
        DataFilter.detrend(filtered[ch], DetrendOperations.CONSTANT.value)

        DataFilter.perform_bandpass(
            filtered[ch],
            fs,
            3.0,
            45.0,
            4,
            FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
            0,
        )

        DataFilter.perform_bandstop(
            filtered[ch],
            fs,
            49.0,
            51.0,
            4,
            FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
            0,
        )

        DataFilter.perform_bandstop(
            filtered[ch],
            fs,
            59.0,
            61.0,
            4,
            FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
            0,
        )

    return filtered


def extract_features(filtered_exg: np.ndarray, fs: int, labels: list[str]) -> dict:
    features = {}
    n_samples = filtered_exg.shape[1]
    nfft = DataFilter.get_nearest_power_of_two(n_samples)

    for ch_idx, label in enumerate(labels):
        signal = filtered_exg[ch_idx].astype(float)

        psd = DataFilter.get_psd_welch(
            signal,
            nfft,
            nfft // 2,
            fs,
            WindowOperations.BLACKMAN_HARRIS.value,
        )

        for band_name, (low, high) in BANDS.items():
            features[f"{label}_{band_name}"] = float(
                DataFilter.get_band_power(psd, low, high)
            )

    return features


def record_feature_window(kb: KnightBoard, label: str, seconds: int, channels: int, save_files=True, subject_id="subject_01"):
    fs = kb.sr if hasattr(kb, "sr") else kb.sampling_rate
    expected_samples = fs * seconds
    eeg_rows = kb.eeg_channels[:channels]
    labels = ELECTRODE_NAMES[:channels]

    # Wait for samples to accumulate, then read the latest window without
    # clearing the BrainFlow buffer. Avoid get_board_data() here because it
    # drains the buffer and can return 0 samples in this collection loop.
    data = None
    deadline = time.time() + seconds + 3.0

    while time.time() < deadline:
        data = kb.board_shim.get_current_board_data(expected_samples)
        if data.shape[1] >= int(expected_samples * 0.90):
            break
        time.sleep(0.2)

    if data is None:
        data = kb.board_shim.get_current_board_data(expected_samples)

    print(f"DEBUG samples collected: {data.shape[1]} / expected {expected_samples}")

    if data.shape[1] < int(expected_samples * 0.90):
        row = {
            "timestamp_utc": utc_now(),
            "window_id": f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{label}",
            "subject_id": subject_id,
            "label": label,
            "reason": "not_enough_samples",
            "samples": data.shape[1],
            "sampling_rate": fs,
            "raw_max_abs": None,
            "raw_min": None,
            "raw_max": None,
            "raw_mean_abs": None,
            "raw_std_min": None,
            "raw_std_max": None,
            "raw_file": "",
            "filtered_file": "",
        }
        return row, False, "not_enough_samples"

    raw_exg = data[eeg_rows, :]

    if raw_exg.shape[1] > expected_samples:
        raw_exg = raw_exg[:, -expected_samples:]

    accepted, reason, stats = quality_check(raw_exg)

    window_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{label}"

    if save_files:
        raw_path = Path("training_recordings/raw_windows") / f"{window_id}_raw.csv"
        save_window_csv(raw_path, raw_exg, labels, fs)
    else:
        raw_path = ""

    if not accepted:
        return {
            "timestamp_utc": utc_now(),
            "label": label,
            "reason": reason,
            "samples": raw_exg.shape[1],
            **stats,
            "raw_file": str(raw_path),
        }, False, reason

    filtered = filter_window(raw_exg, fs)

    if save_files:
        filtered_path = Path("training_recordings/filtered_windows") / f"{window_id}_filtered.csv"
        save_window_csv(filtered_path, filtered, labels, fs)
    else:
        filtered_path = ""

    features = extract_features(filtered, fs, labels)

    row = {
        "timestamp_utc": utc_now(),
        "window_id": window_id,
        "subject_id": subject_id,
        "label": label,
        "samples": raw_exg.shape[1],
        "sampling_rate": fs,
        **stats,
        "raw_file": str(raw_path),
        "filtered_file": str(filtered_path),
        **features,
    }

    return row, True, "accepted"


def collect_training(args):
    ensure_dirs()

    kb = KnightBoard(args.serial_port, args.channels)

    accepted = 0
    attempts = 0
    max_attempts = args.windows * 5

    try:
        kb.start_stream()

        print("\n=== Training Data Collection ===")
        print(f"label:       {args.label}")
        print(f"channels:    {args.channels}")
        print(f"seconds:     {args.seconds}")
        print(f"target:      {args.windows} accepted windows")
        print("================================\n")

        while accepted < args.windows and attempts < max_attempts:
            attempts += 1

            if not args.auto:
                input(f"\nPress Enter to record {args.label} window {accepted + 1}/{args.windows}...")

            row, ok, reason = record_feature_window(
                kb,
                label=args.label,
                seconds=args.seconds,
                channels=args.channels,
                save_files=True,
                subject_id=args.subject_id,
            )

            if ok:
                append_csv_row(FEATURES_CSV, row)
                accepted += 1
                print(f"ACCEPTED {accepted}/{args.windows} | max_abs={row['raw_max_abs']:.2f}")
            else:
                if row is None:
                    row = {
                        "timestamp_utc": utc_now(),
                        "window_id": "",
                        "label": args.label,
                        "reason": reason,
                        "samples": 0,
                        "sampling_rate": "",
                        "raw_max_abs": "",
                        "raw_min": "",
                        "raw_max": "",
                        "raw_mean_abs": "",
                        "raw_std_min": "",
                        "raw_std_max": "",
                        "raw_file": "",
                        "filtered_file": "",
                    }

                append_csv_row(Path("training_recordings/rejected_windows.csv"), row)
                print(f"REJECTED | reason={reason}")

        print("\nFinished collection.")
        print(f"Accepted windows: {accepted}")
        print(f"Features CSV: {FEATURES_CSV}")

    finally:
        kb.stop_stream()


def train_model(args):
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Missing {FEATURES_CSV}. Record training data first.")

    df = pd.read_csv(FEATURES_CSV)

    feature_cols = [
        c for c in df.columns
        if any(c.endswith(f"_{band}") for band in BANDS.keys())
    ]

    if len(feature_cols) == 0:
        raise RuntimeError("No feature columns found.")

    X = df[feature_cols]
    y = df["label"]

    print("\n=== Training Model ===")
    print("Classes:")
    print(y.value_counts())
    print(f"Feature columns: {len(feature_cols)}")

    if y.nunique() < 2:
        raise RuntimeError("Need at least 2 classes to train. Example: focus and not_focus.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
        )),
    ])

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "classes": sorted(y.unique().tolist()),
        "seconds_per_window": args.seconds,
        "channels": args.channels,
        "electrode_names": ELECTRODE_NAMES[:args.channels],
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    print(f"\nSaved model: {MODEL_PATH}")


def predict_3min(args):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}. Run train first.")

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]

    kb = KnightBoard(args.serial_port, args.channels)

    window_seconds = args.seconds
    total_seconds = args.minutes * 60
    total_windows = total_seconds // window_seconds

    predictions = []
    probabilities = []

    try:
        kb.start_stream()

        print("\n=== 3-Minute Focus Prediction ===")
        print(f"duration:        {args.minutes} min")
        print(f"window_seconds:  {window_seconds}")
        print(f"total_windows:   {total_windows}")
        print("=================================\n")

        for i in range(int(total_windows)):
            print(f"Recording window {i + 1}/{int(total_windows)}...")

            row, ok, reason = record_feature_window(
                kb,
                label="inference",
                seconds=window_seconds,
                channels=args.channels,
                save_files=False,
            )

            if not ok:
                print(f"Rejected inference window: {reason}")
                continue

            X = pd.DataFrame([row])[feature_cols]

            pred = model.predict(X)[0]
            predictions.append(pred)

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]
                probabilities.append(proba)
                class_names = model.classes_
                proba_text = ", ".join(
                    f"{cls}={p:.2f}" for cls, p in zip(class_names, proba)
                )
                print(f"Prediction: {pred} | {proba_text}")
            else:
                print(f"Prediction: {pred}")

        print("\n=== Final Result ===")

        if len(predictions) == 0:
            print("No valid windows. Improve electrode contact/reference and retry.")
            return

        counts = pd.Series(predictions).value_counts()
        majority_label = counts.index[0]

        print("Window votes:")
        print(counts.to_string())

        if probabilities:
            avg_proba = np.mean(np.vstack(probabilities), axis=0)
            class_names = model.classes_

            print("\nAverage probabilities:")
            for cls, p in zip(class_names, avg_proba):
                print(f"{cls}: {p:.3f}")

            final_label = class_names[int(np.argmax(avg_proba))]
        else:
            final_label = majority_label

        valid_ratio = len(predictions) / total_windows

        print(f"\nValid windows: {len(predictions)}/{int(total_windows)} ({valid_ratio:.1%})")
        print(f"Final decision: {final_label}")

    finally:
        kb.stop_stream()


def main():
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(dest="mode", required=True)

    p_collect = sub.add_parser("collect")
    p_collect.add_argument("--label", required=True, choices=["focus", "medium", "not_focus", "baseline", "relaxed"])
    p_collect.add_argument("--windows", type=int, default=20)
    p_collect.add_argument("--seconds", type=int, default=5)
    p_collect.add_argument("--channels", type=int, default=8)
    p_collect.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)
    p_collect.add_argument("--auto", action="store_true")
    p_collect.add_argument("--subject-id", default="subject_01")

    p_train = sub.add_parser("train")
    p_train.add_argument("--seconds", type=int, default=5)
    p_train.add_argument("--channels", type=int, default=8)

    p_predict = sub.add_parser("predict")
    p_predict.add_argument("--minutes", type=int, default=3)
    p_predict.add_argument("--seconds", type=int, default=5)
    p_predict.add_argument("--channels", type=int, default=8)
    p_predict.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)

    args = parser.parse_args()

    if args.mode == "collect":
        collect_training(args)
    elif args.mode == "train":
        train_model(args)
    elif args.mode == "predict":
        predict_3min(args)


if __name__ == "__main__":
    main()