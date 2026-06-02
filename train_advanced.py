"""
Advanced EEG Training Pipeline
Pivots to CLASSIFICATION with TEMPORAL FEATURE ENGINEERING.

Features:
1. Temporal Context: Rolling Mean/Std over 5s windows (Brain states are time-dependent)
2. Subject Normalization: Standard Scaling per session (Removing individual baseline bias)
3. Target: Binary Classification (High vs Low state) - much easier/robust than regression

This approach matches how BCI systems actually work.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score
from catboost import CatBoostClassifier
from data_loader import load_all_sessions
import warnings
warnings.filterwarnings('ignore')

# Plotting style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.facecolor'] = '#1a1a2e'
plt.rcParams['axes.facecolor'] = '#16213e'
plt.rcParams['text.color'] = '#eaeaea'
plt.rcParams['axes.labelcolor'] = '#eaeaea'
plt.rcParams['xtick.color'] = '#eaeaea'
plt.rcParams['ytick.color'] = '#eaeaea'

OUTPUT_DIR = Path('model_output_advanced')
OUTPUT_DIR.mkdir(exist_ok=True)

# We will train classifiers for these states
# Focus: High vs Low
# Stress: High vs Low
# Engagement: High vs Low
TARGETS = ['Focus', 'Stress', 'Engagement']


def load_and_engineer_features():
    """Load all sessions with temporal features and session normalization."""
    print("[1/5] Loading data & Engineering Temporal Features...")

    df, feature_cols = load_all_sessions(
        temporal_features=True,
        session_normalize=True,
        target_cols=TARGETS
    )

    # Drop rows with NaNs (interpolation edge cases)
    df = df.dropna()

    print(f"    Total engineered samples: {len(df):,}")
    print(f"    Feature count: {len(feature_cols)}")
    print(f"    Unique players: {df['player_id'].nunique()}")

    return df, feature_cols


def train_classifiers(df, feature_cols):
    """Train binary classifiers (High vs Low) for each cognitive state."""
    print("\n[2/5] Training Classifiers (High vs Low)...")

    results = {}

    for target in TARGETS:
        print(f"    Training model for: {target.upper()}")

        X = df[feature_cols]
        groups = df['player_id']  # Split by player to test generalization

        # Dynamic K-Fold based on number of unique players
        n_players = len(groups.unique())
        n_splits = min(5, n_players)
        print(f"    Validation: {n_splits}-Fold Cross-Subject CV (Players: {n_players})")

        gkf = GroupKFold(n_splits=n_splits)

        fold_metrics = []
        feature_importances = []

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, groups=groups)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]

            # Binary threshold computed on TRAINING data only.
            # "High" = above training median, "Low" = at or below.
            # This prevents the validation set's distribution from
            # influencing the split, which would be data leakage.
            y_train_continuous = df[target].iloc[train_idx]
            y_val_continuous = df[target].iloc[val_idx]
            threshold = y_train_continuous.median()
            y_train = (y_train_continuous > threshold).astype(int)
            y_val = (y_val_continuous > threshold).astype(int)

            model = CatBoostClassifier(
                iterations=500,
                depth=6,
                learning_rate=0.05,
                verbose=False,
                allow_writing_files=False
            )

            model.fit(X_train, y_train)
            pred = model.predict(X_val)

            acc = accuracy_score(y_val, pred)
            f1 = f1_score(y_val, pred)
            fold_metrics.append((acc, f1))
            feature_importances.append(model.get_feature_importance())

        # Average results across folds
        avg_acc = np.mean([m[0] for m in fold_metrics])
        avg_f1 = np.mean([m[1] for m in fold_metrics])
        avg_imp = np.mean(feature_importances, axis=0)

        print(f"      Accuracy: {avg_acc:.1%} | F1 Score: {avg_f1:.3f}")

        results[target] = {
            'accuracy': avg_acc,
            'f1': avg_f1,
            'importances': pd.Series(avg_imp, index=feature_cols).sort_values(ascending=False),
            'model': model  # Last fold model (for feature analysis)
        }

    return results


def visualize_results(results):
    """Generate performance bar chart and per-target feature importance plots."""
    print("\n[3/5] Visualizing Performance...")

    # 1. Performance Bar Chart
    metrics_df = pd.DataFrame({
        target: [res['accuracy'], res['f1']]
        for target, res in results.items()
    }, index=['Accuracy', 'F1 Score'])

    ax = metrics_df.T.plot(kind='bar', figsize=(10, 6), color=['#e94560', '#3498db'])
    plt.title('Cognitive State Classification Performance', fontsize=14, color='white')
    plt.ylim(0, 1.0)
    plt.axhline(0.5, color='gray', linestyle='--', label='Random Chance')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'classification_performance.png')
    plt.close()

    # 2. Top Features per Target
    for target, res in results.items():
        plt.figure(figsize=(10, 8))
        top_feat = res['importances'].head(15)
        # Color code: Temporal (mean/std) vs Instantaneous
        colors = []
        for f in top_feat.index:
            if 'mean' in f: colors.append('#e94560')   # Red = Mean Trend
            elif 'std' in f: colors.append('#f1c40f')   # Yellow = Variability
            else: colors.append('#3498db')               # Blue = Instantaneous

        top_feat.sort_values().plot(kind='barh', color=colors)
        plt.title(f'Top Predictors for {target}', fontsize=14, color='white')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'features_{target}.png')
        plt.close()


def save_summary(results):
    """Write a plain-text summary report to disk."""
    print("\n[4/5] Saving Summary...")
    with open(OUTPUT_DIR / 'advanced_report.txt', 'w') as f:
        f.write("ADVANCED EEG CLASSIFICATION REPORT\n")
        f.write("==================================\n\n")
        f.write("Methodology:\n")
        f.write("- Inputs: Rolling Mean/Std (5s) + Instantaneous Power\n")
        f.write("- Normalization: Z-Score per session (Subject-adaptive)\n")
        f.write("  NOTE: Full-session stats used (offline simplification).\n")
        f.write("  Real-time systems should use calibration-based normalization.\n")
        f.write("- Target: Binary Classification (High vs Low)\n")
        f.write("- Threshold: Computed per-fold on training data only\n")
        f.write("- Validation: GroupKFold (Cross-Subject Generalization)\n\n")

        f.write("RESULTS:\n")
        for t, res in results.items():
            f.write(f"\nTarget: {t.upper()}\n")
            f.write(f"  Accuracy: {res['accuracy']:.1%}\n")
            f.write(f"  F1 Score: {res['f1']:.3f}\n")
            f.write("  Top 3 Features:\n")
            for name, imp in res['importances'].head(3).items():
                f.write(f"    - {name}: {imp:.1f}\n")


if __name__ == "__main__":
    df, feature_cols = load_and_engineer_features()
    results = train_classifiers(df, feature_cols)
    visualize_results(results)
    save_summary(results)
    print(f"\n[5/5] Done! Results saved to {OUTPUT_DIR}")
