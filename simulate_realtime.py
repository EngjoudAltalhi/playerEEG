"""
Real-Time EEG POC Simulation
----------------------------
Simulates a live headset stream by reading a file row-by-row.
Includes a "Calibration Phase" and "Live Prediction".

How it works:
1. Trains a model on most available data (holding out sessions for demo).
2. Picks a held-out session to simulate (no data leakage).
3. Streams data 1 row at a time.
4. Maintains a rolling buffer (last 5s) to calculate features.
5. Predicts Cognitive State in real-time.

Note on normalization mismatch:
  Training uses full-session Z-score normalization (sees entire session).
  This demo uses calibration-based normalization (first 10 seconds only).
  This is an inherent train/inference gap, acceptable for a POC.
  A production system would use online/adaptive normalization for both.
"""

import time
import random
import numpy as np
import pandas as pd
from pathlib import Path
from collections import deque
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
import colorama
from colorama import Fore, Style
from data_loader import load_all_sessions

colorama.init()

DATA_DIR = Path('eeg_data')
TARGET = 'Engagement'
CALIBRATION_SAMPLES = 10  # Seconds of data collected before going live
BUFFER_SIZE = 5           # Rolling window size (seconds at ~1Hz)
DEMO_LENGTH = 50          # How many live samples to show before stopping


def train_final_model():
    """
    Trains a model, holding out sessions for the demo.

    Returns the model, feature column names, list of held-out session names,
    and the binary threshold (computed from training data only).
    """
    print(f"{Fore.CYAN}[SYSTEM] Loading data and training model...{Style.RESET_ALL}")

    df, feature_cols = load_all_sessions(
        temporal_features=True,
        session_normalize=True,
        target_cols=[TARGET]
    )
    df = df.dropna()

    # Hold out 3 sessions for demo (these are NEVER seen during training)
    all_sessions = df['session_id'].unique()
    rng = np.random.RandomState(42)
    n_holdout = min(3, len(all_sessions))
    holdout_sessions = list(rng.choice(all_sessions, size=n_holdout, replace=False))

    train_df = df[~df['session_id'].isin(holdout_sessions)]

    # Binary target: threshold from training data only
    threshold = train_df[TARGET].median()
    y_train = (train_df[TARGET] > threshold).astype(int)
    X_train = train_df[feature_cols]

    model = CatBoostClassifier(
        iterations=300, depth=6, learning_rate=0.05,
        verbose=False, allow_writing_files=False
    )
    model.fit(X_train, y_train)

    print(f"{Fore.GREEN}[SYSTEM] Model trained on {len(train_df):,} samples{Style.RESET_ALL}")
    print(f"{Fore.GREEN}[SYSTEM] Held out {n_holdout} sessions for demo: {holdout_sessions}{Style.RESET_ALL}")

    return model, feature_cols, holdout_sessions, threshold


def simulate_stream(model, feature_cols, holdout_sessions, threshold):
    """
    Simulates real-time streaming from a held-out session.

    Phases:
    1. Calibration (first 10 seconds): Collects raw data to establish baseline
       normalization parameters. No predictions during this phase.
    2. Live Prediction: Processes each incoming sample through the feature
       engineering pipeline and makes predictions.
    """
    # Pick a random held-out session (never seen during training)
    available = [
        s for s in (DATA_DIR / 'sessions').iterdir()
        if s.name in holdout_sessions
    ]
    if not available:
        print(f"{Fore.RED}[ERROR] No held-out sessions found on disk.{Style.RESET_ALL}")
        return

    session = random.choice(available)
    print(f"\n{Fore.YELLOW}[DEMO] Streaming Session: {session.name} (NOT in training data){Style.RESET_ALL}")

    bp_df = pd.read_csv(session / 'band_power.csv')

    # Real-time buffer (stores last N seconds of raw data for rolling features)
    buffer = deque(maxlen=BUFFER_SIZE)

    # Calibration state
    calibration_data = []
    is_calibrated = False
    scaler = StandardScaler()

    # Display header (label matches the actual target being predicted)
    target_label = TARGET.upper()
    print("-" * 65)
    print(f"{'TIME':<8} | {'STATUS':<15} | {'RAW BETA':<10} | {'PREDICTION':<15} | {'CONFIDENCE'}")
    print("-" * 65)

    live_sample_count = 0

    for _, row in bp_df.iterrows():
        timestamp = row['time']
        raw_features = row.drop('time').values.astype(float)  # 25 features
        raw_feat_dict = row.drop('time').to_dict()

        # Update rolling buffer
        buffer.append(raw_features)

        # --- CALIBRATION PHASE ---
        if not is_calibrated:
            calibration_data.append(raw_features)

            status = f"{Fore.BLUE}CALIBRATING {len(calibration_data)}/{CALIBRATION_SAMPLES}...{Style.RESET_ALL}"
            print(f"{timestamp:<8.1f} | {status:<25} | {raw_features[2]:<10.2f} | {'...':<15} | {'...'}")

            if len(calibration_data) >= CALIBRATION_SAMPLES:
                # Process calibration data into full feature vectors
                # (matching the training pipeline: instant + rolling mean + rolling std)
                cal_feats = []
                temp_buff = deque(maxlen=BUFFER_SIZE)
                for cf in calibration_data:
                    temp_buff.append(cf)
                    cal_mean = np.mean(temp_buff, axis=0)
                    cal_std = np.std(temp_buff, axis=0)
                    cal_feats.append(np.concatenate([cf, cal_mean, cal_std]))

                # Fit scaler on the ENGINEERED calibration features (75-dim),
                # not on raw 25-dim data. This ensures the scaler dimensions
                # match the live feature vectors.
                scaler.fit(cal_feats)
                is_calibrated = True
                print(f"{Fore.GREEN}>>> CALIBRATION COMPLETE! SYSTEM LIVE. <<<{Style.RESET_ALL}")

            time.sleep(0.2)  # Fast-forward calibration for demo
            continue

        # --- LIVE PREDICTION PHASE ---

        # Build feature vector (matching training: instant + rolling mean + rolling std)
        buffer_arr = np.array(buffer)
        current_mean = np.mean(buffer_arr, axis=0)   # 25 means
        current_std = np.std(buffer_arr, axis=0)      # 25 stds
        live_feature_vector = np.concatenate([raw_features, current_mean, current_std])

        # Verify feature alignment
        if len(live_feature_vector) != len(feature_cols):
            print(f"{Fore.RED}[ERROR] Feature mismatch: expected {len(feature_cols)}, "
                  f"got {len(live_feature_vector)}{Style.RESET_ALL}")
            break

        # Normalize using calibration-phase statistics
        X_live = scaler.transform([live_feature_vector])

        # Predict
        pred_prob = model.predict_proba(X_live)[0]
        prediction = np.argmax(pred_prob)

        # Display (label matches the actual predicted target)
        if prediction == 1:
            label = f"{Fore.GREEN}HIGH {target_label}{Style.RESET_ALL}"
        else:
            label = f"{Fore.RED}LOW {target_label} {Style.RESET_ALL}"
        confidence = f"{max(pred_prob):.2%}"

        # Beta Power (proxy for display)
        beta_val = raw_feat_dict.get('AF3/betaL', 0)

        print(f"{timestamp:<8.1f} | {Fore.WHITE}LIVE MONITOR   {Style.RESET_ALL} | {beta_val:<10.2f} | {label:<25} | {confidence}")

        time.sleep(0.5)  # Simulate ~1Hz (accelerated 2x for demo)

        live_sample_count += 1
        if live_sample_count >= DEMO_LENGTH:
            print(f"\n[DEMO] Stopped after {DEMO_LENGTH} live samples.")
            break


if __name__ == "__main__":
    print(f"{Fore.MAGENTA}=== EEG REAL-TIME DEMO ==={Style.RESET_ALL}")
    model, cols, holdout, thresh = train_final_model()
    simulate_stream(model, cols, holdout, thresh)
