"""
Shared Data Loading Module
--------------------------
Provides consistent data loading, feature engineering, and preprocessing
for all training and analysis scripts.

This module eliminates duplicated loading logic across train_models.py,
train_advanced.py, diagnose_generalization.py, and simulate_realtime.py.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler


DEFAULT_DATA_DIR = Path(__file__).parent / 'eeg_data'
ALL_TARGETS = ['Engagement', 'Excitement', 'Stress', 'Relaxation', 'Interest', 'Focus']


def get_player_id(session_dir):
    """
    Build a globally unique player ID from session metadata.

    The dataset has 10 distinct players: 5 amateurs (IDs 0-4) and 5 pros
    (IDs 0-4). The raw player number alone is ambiguous (amateur player 1
    is a different person from pro player 1), so we read the team from
    meta_info.json to create composite IDs like 'amateurs_1' or 'pros_3'.

    Parameters
    ----------
    session_dir : Path
        Path to a session directory (e.g., eeg_data/sessions/match_0_player_1).

    Returns
    -------
    str
        Unique player identifier (e.g., 'amateurs_1', 'pros_3').
    """
    meta_file = session_dir / 'meta_info.json'
    parts = session_dir.name.split('_')
    player_num = parts[3]

    if meta_file.exists():
        with open(meta_file) as f:
            meta = json.load(f)
        team = meta.get('team', 'unknown')
    else:
        team = 'unknown'

    return f"{team}_{player_num}"


def load_all_sessions(data_dir=None, temporal_features=False, window_size=5,
                      session_normalize=False, target_cols=None):
    """
    Load all EEG sessions and combine into a single DataFrame.

    Handles the full pipeline: glob session dirs -> read CSVs -> interpolate
    metrics to match band_power timestamps -> optionally add temporal features
    -> optionally normalize per session -> combine with metadata.

    Parameters
    ----------
    data_dir : Path or str, optional
        Path to the processed EEG data directory. Defaults to 'eeg_data'.
    temporal_features : bool, default False
        If True, add rolling mean and rolling std features computed over
        `window_size` samples. This triples the feature count (25 raw ->
        75 total: 25 instant + 25 mean + 25 std).
    window_size : int, default 5
        Number of samples for the rolling window (~5 seconds at 1Hz).
    session_normalize : bool, default False
        If True, Z-score normalize all features within each session.
        NOTE: This uses full-session statistics, which means each sample's
        normalized value is computed using future data from the same session.
        This is acceptable for offline analysis but does not match a real-time
        inference scenario. For real-time use, see the calibration-based
        approach in simulate_realtime.py.
    target_cols : list of str, optional
        Which cognitive metric columns to include as targets. Defaults to
        all 6: Engagement, Excitement, Stress, Relaxation, Interest, Focus.

    Returns
    -------
    df : pd.DataFrame
        Combined DataFrame with feature columns, target columns, 'session_id',
        and 'player_id'. Index is reset (0-based integer).
    feature_cols : list of str
        Ordered list of feature column names (excludes targets, session_id,
        player_id).
    """
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    data_dir = Path(data_dir)

    if target_cols is None:
        target_cols = list(ALL_TARGETS)

    sessions_dir = data_dir / 'sessions'
    all_data = []

    for session_dir in sorted(sessions_dir.iterdir()):
        if not session_dir.is_dir():
            continue

        bp_file = session_dir / 'band_power.csv'
        met_file = session_dir / 'metrics.csv'

        if not bp_file.exists() or not met_file.exists():
            continue

        # Load raw data
        bp = pd.read_csv(bp_file).set_index('time')
        met = pd.read_csv(met_file).set_index('time')

        # Start with band power as feature base
        features = bp.copy()

        # Temporal feature engineering (rolling statistics)
        if temporal_features:
            rolled_mean = features.rolling(
                window=window_size, min_periods=1
            ).mean().add_suffix('_mean5s')
            rolled_std = features.rolling(
                window=window_size, min_periods=1
            ).std().add_suffix('_std5s')
            rolled_std = rolled_std.fillna(0)  # First sample std is NaN
            features = pd.concat([features, rolled_mean, rolled_std], axis=1)

        # Per-session Z-score normalization
        if session_normalize:
            scaler = StandardScaler()
            features = pd.DataFrame(
                scaler.fit_transform(features),
                index=features.index,
                columns=features.columns
            )

        # Align target metrics to feature timestamps via linear interpolation
        combined = features.copy()
        for col in target_cols:
            if col in met.columns:
                combined[col] = np.interp(
                    combined.index, met.index, met[col].values
                )
            else:
                combined[col] = np.nan

        # Metadata columns
        combined['session_id'] = session_dir.name
        combined['player_id'] = get_player_id(session_dir)

        all_data.append(combined)

    if not all_data:
        raise FileNotFoundError(
            f"No valid sessions found in {sessions_dir}. "
            "Each session needs both band_power.csv and metrics.csv."
        )

    df = pd.concat(all_data, ignore_index=True)

    # Determine feature columns: everything except targets and metadata
    non_feature = set(target_cols) | {'session_id', 'player_id'}
    feature_cols = [c for c in df.columns if c not in non_feature]

    return df, feature_cols


if __name__ == '__main__':
    # Quick sanity check when run directly
    print("Loading sessions (raw features)...")
    df, feat_cols = load_all_sessions()
    print(f"  Samples: {len(df):,}")
    print(f"  Features: {len(feat_cols)}")
    print(f"  Players: {df['player_id'].nunique()} unique")
    print(f"  Player IDs: {sorted(df['player_id'].unique())}")
    print(f"  Sessions: {df['session_id'].nunique()}")

    print("\nLoading sessions (temporal + normalized)...")
    df2, feat_cols2 = load_all_sessions(temporal_features=True, session_normalize=True)
    print(f"  Samples: {len(df2):,}")
    print(f"  Features: {len(feat_cols2)}")

    print("\nData loader is working correctly.")
