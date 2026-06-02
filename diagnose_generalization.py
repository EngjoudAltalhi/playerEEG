"""
Diagnose Model Generalization
Compares "Within-Subject" vs "Cross-Subject" performance to identify if
individual variability is the bottleneck.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from data_loader import load_all_sessions
import warnings
warnings.filterwarnings('ignore')


def test_generalization():
    df, feature_cols = load_all_sessions()
    target_col = 'Focus'  # Test on single target for clarity

    print(f"Data Loaded: {len(df)} rows, {df['player_id'].nunique()} players")
    print(f"Player IDs: {sorted(df['player_id'].unique())}")
    print(f"Target: {target_col}\n")

    # 1. WITHIN-SUBJECT TEST
    # Train on first 80% of a player's data, Test on last 20%
    print("=== EXPERIMENT 1: WITHIN-SUBJECT (Personalized) ===")
    r2_scores = []

    for player in sorted(df['player_id'].unique()):
        player_df = df[df['player_id'] == player]
        if len(player_df) < 100:
            continue

        # Time-series split
        split_idx = int(len(player_df) * 0.8)
        train = player_df.iloc[:split_idx]
        test = player_df.iloc[split_idx:]

        X_train = train[feature_cols]
        y_train = train[target_col]
        X_test = test[feature_cols]
        y_test = test[target_col]

        model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = r2_score(y_test, pred)
        r2_scores.append(score)
        print(f"  Player {player}: R2 = {score:.4f}")

    print(f"AVERAGE WITHIN-SUBJECT R2: {np.mean(r2_scores):.4f}\n")

    # 2. CROSS-SUBJECT TEST (Leave-One-Subject-Out)
    print("=== EXPERIMENT 2: CROSS-SUBJECT (Generalized) ===")
    cross_r2_scores = []

    for player in sorted(df['player_id'].unique()):
        train = df[df['player_id'] != player]
        test = df[df['player_id'] == player]

        X_train = train[feature_cols]
        y_train = train[target_col]
        X_test = test[feature_cols]
        y_test = test[target_col]

        model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = r2_score(y_test, pred)
        cross_r2_scores.append(score)
        print(f"  Test on Player {player}: R2 = {score:.4f}")

    print(f"AVERAGE CROSS-SUBJECT R2: {np.mean(cross_r2_scores):.4f}")


if __name__ == "__main__":
    test_generalization()
