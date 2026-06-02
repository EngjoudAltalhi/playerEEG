"""
EEG Cognitive State Prediction - Model Training
Trains multiple models to predict cognitive metrics from EEG band power.

Best practices implemented:
- Session-level train/test split (no data leakage)
- Multiple model comparison (CatBoost, RandomForest, MLP)
- Comprehensive evaluation metrics
- Visualization of results
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor
from data_loader import load_all_sessions
import warnings
warnings.filterwarnings('ignore')

# Plotting style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.facecolor'] = '#1a1a2e'
plt.rcParams['axes.facecolor'] = '#16213e'
plt.rcParams['axes.edgecolor'] = '#e94560'
plt.rcParams['axes.labelcolor'] = '#eaeaea'
plt.rcParams['text.color'] = '#eaeaea'
plt.rcParams['xtick.color'] = '#eaeaea'
plt.rcParams['ytick.color'] = '#eaeaea'
plt.rcParams['grid.color'] = '#0f3460'
plt.rcParams['legend.facecolor'] = '#16213e'
plt.rcParams['legend.edgecolor'] = '#e94560'

# Constants
OUTPUT_DIR = Path('model_output')
TARGET_COLS = ['Engagement', 'Excitement', 'Stress', 'Relaxation', 'Interest', 'Focus']


def load_all_data():
    """Load all session data using the shared data loader."""
    print("[1/6] Loading data from processed EEG files...")

    df, feature_cols = load_all_sessions(target_cols=TARGET_COLS)

    print(f"    Loaded {df['session_id'].nunique()} sessions")
    print(f"    Total samples: {len(df):,}")
    print(f"    Features: {len(feature_cols)}")
    print(f"    Targets: {len(TARGET_COLS)}")

    return df, feature_cols


def session_split(df, test_size=0.2, random_state=42):
    """
    Split data at SESSION level to prevent data leakage.
    Samples from same session stay together in train OR test, never both.
    """
    print("\n[2/6] Splitting data (session-level, no leakage)...")

    sessions = df['session_id'].unique()
    np.random.seed(random_state)
    np.random.shuffle(sessions)

    n_test = int(len(sessions) * test_size)
    test_sessions = sessions[:n_test]
    train_sessions = sessions[n_test:]

    train_df = df[df['session_id'].isin(train_sessions)].copy()
    test_df = df[df['session_id'].isin(test_sessions)].copy()

    print(f"    Train sessions: {len(train_sessions)} ({len(train_df):,} samples)")
    print(f"    Test sessions: {len(test_sessions)} ({len(test_df):,} samples)")

    return train_df, test_df


def prepare_features(train_df, test_df, feature_cols):
    """Prepare feature matrices and target vectors."""
    print("\n[3/6] Preparing features...")

    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values

    y_train = train_df[TARGET_COLS].values
    y_test = test_df[TARGET_COLS].values

    # Handle any NaN values
    X_train = np.nan_to_num(X_train, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)
    y_train = np.nan_to_num(y_train, nan=0.0)
    y_test = np.nan_to_num(y_test, nan=0.0)

    # Scale features for MLP (tree-based models don't need scaling)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"    X_train shape: {X_train.shape}")
    print(f"    X_test shape: {X_test.shape}")
    print(f"    y_train shape: {y_train.shape}")

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


def train_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, feature_cols):
    """Train multiple models and evaluate."""
    print("\n[4/6] Training models...")

    results = {}
    predictions = {}

    # We'll train one model per target (multi-output regression)
    models_config = {
        'CatBoost': lambda: CatBoostRegressor(
            iterations=500,
            learning_rate=0.1,
            depth=6,
            verbose=False,
            random_state=42
        ),
        'RandomForest': lambda: RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            n_jobs=-1,
            random_state=42
        ),
        'MLP': lambda: MLPRegressor(
            hidden_layer_sizes=(64, 32),
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            random_state=42
        )
    }

    for model_name, model_factory in models_config.items():
        print(f"\n    Training {model_name}...")

        model_results = {'targets': {}, 'overall': {}}
        model_preds = np.zeros_like(y_test)

        # Accumulate feature importances across all targets, then average.
        # (Previous version overwrote per-target, keeping only the last one.)
        importance_accumulator = []

        for i, target in enumerate(TARGET_COLS):
            # Use scaled data for MLP, raw for tree-based
            if model_name == 'MLP':
                X_tr, X_te = X_train_scaled, X_test_scaled
            else:
                X_tr, X_te = X_train, X_test

            model = model_factory()
            model.fit(X_tr, y_train[:, i])
            pred = model.predict(X_te)
            model_preds[:, i] = pred

            # Calculate metrics for this target
            mse = mean_squared_error(y_test[:, i], pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test[:, i], pred)
            r2 = r2_score(y_test[:, i], pred)

            model_results['targets'][target] = {
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }

            # Collect feature importance for tree-based models
            if model_name == 'CatBoost':
                importance_accumulator.append(
                    dict(zip(feature_cols, model.get_feature_importance()))
                )
            elif model_name == 'RandomForest':
                importance_accumulator.append(
                    dict(zip(feature_cols, model.feature_importances_))
                )

        # Average feature importances across all targets
        if importance_accumulator:
            avg_importance = {}
            for feat in feature_cols:
                avg_importance[feat] = np.mean([imp[feat] for imp in importance_accumulator])
            model_results['feature_importance'] = avg_importance

        # Overall metrics (average across targets)
        overall_rmse = np.mean([v['RMSE'] for v in model_results['targets'].values()])
        overall_mae = np.mean([v['MAE'] for v in model_results['targets'].values()])
        overall_r2 = np.mean([v['R2'] for v in model_results['targets'].values()])

        model_results['overall'] = {
            'RMSE': overall_rmse,
            'MAE': overall_mae,
            'R2': overall_r2
        }

        results[model_name] = model_results
        predictions[model_name] = model_preds

        print(f"      Overall R2: {overall_r2:.4f}, RMSE: {overall_rmse:.4f}")

    return results, predictions


def plot_results(results, predictions, y_test):
    """Generate comprehensive visualizations."""
    print("\n[5/6] Generating visualizations...")

    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. Model Comparison Bar Chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    models = list(results.keys())
    metrics = ['R2', 'RMSE', 'MAE']
    colors = ['#e94560', '#3498db', '#2ecc71']

    for ax, metric, color in zip(axes, metrics, colors):
        values = [results[m]['overall'][metric] for m in models]
        bars = ax.bar(models, values, color=color, alpha=0.8, edgecolor='white')
        ax.set_title(f'Overall {metric}', fontsize=12, fontweight='bold', color='#eaeaea')
        ax.set_ylabel(metric)

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)

    plt.suptitle('Model Comparison', fontsize=14, fontweight='bold', color='#eaeaea', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print("    Saved: model_comparison.png")

    # 2. Per-Target R2 Heatmap
    fig, ax = plt.subplots(figsize=(10, 6))

    r2_data = np.array([[results[m]['targets'][t]['R2'] for t in TARGET_COLS] for m in models])

    sns.heatmap(r2_data, annot=True, fmt='.3f', cmap='RdYlGn',
                xticklabels=TARGET_COLS, yticklabels=models, ax=ax,
                vmin=0, vmax=1, cbar_kws={'label': 'R2 Score'})
    ax.set_title('R2 Score by Model and Target', fontsize=14, fontweight='bold', color='#eaeaea')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'r2_heatmap.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print("    Saved: r2_heatmap.png")

    # 3. Actual vs Predicted (for best model)
    best_model = max(results.keys(), key=lambda m: results[m]['overall']['R2'])
    best_preds = predictions[best_model]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (ax, target) in enumerate(zip(axes, TARGET_COLS)):
        ax.scatter(y_test[:, i], best_preds[:, i], alpha=0.3, s=5, c='#e94560')

        # Perfect prediction line
        min_val = min(y_test[:, i].min(), best_preds[:, i].min())
        max_val = max(y_test[:, i].max(), best_preds[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'w--', linewidth=2, label='Perfect')

        r2 = results[best_model]['targets'][target]['R2']
        ax.set_title(f'{target} (R2={r2:.3f})', fontsize=11, fontweight='bold', color='#eaeaea')
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')

    plt.suptitle(f'Actual vs Predicted ({best_model})',
                 fontsize=14, fontweight='bold', color='#eaeaea', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'actual_vs_predicted.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print("    Saved: actual_vs_predicted.png")

    # 4. Feature Importance (CatBoost - averaged across all targets)
    if 'feature_importance' in results['CatBoost']:
        fig, ax = plt.subplots(figsize=(12, 8))

        importance = results['CatBoost']['feature_importance']
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)

        features = [f[0] for f in sorted_features[:20]]
        values = [f[1] for f in sorted_features[:20]]

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))

        y_pos = np.arange(len(features))
        ax.barh(y_pos, values[::-1], color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features[::-1])
        ax.set_xlabel('Importance')
        ax.set_title('Top 20 Feature Importances (CatBoost, avg across targets)',
                     fontsize=14, fontweight='bold', color='#e94560')

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        print("    Saved: feature_importance.png")

    # 5. Residual Distribution
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (ax, target) in enumerate(zip(axes, TARGET_COLS)):
        residuals = y_test[:, i] - best_preds[:, i]
        ax.hist(residuals, bins=50, color='#e94560', alpha=0.7, edgecolor='white')
        ax.axvline(0, color='white', linestyle='--', linewidth=2)
        ax.set_title(f'{target} Residuals', fontsize=11, fontweight='bold', color='#eaeaea')
        ax.set_xlabel('Residual (Actual - Predicted)')
        ax.set_ylabel('Frequency')

    plt.suptitle(f'Residual Distribution ({best_model})',
                 fontsize=14, fontweight='bold', color='#eaeaea', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'residuals.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print("    Saved: residuals.png")


def save_report(results, train_df, test_df, feature_cols):
    """Save detailed results report."""
    print("\n[6/6] Saving results report...")

    report_path = OUTPUT_DIR / 'training_report.txt'

    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("     EEG COGNITIVE STATE PREDICTION - TRAINING REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("DATA SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total samples: {len(train_df) + len(test_df):,}\n")
        f.write(f"Training samples: {len(train_df):,}\n")
        f.write(f"Test samples: {len(test_df):,}\n")
        f.write(f"Features: {len(feature_cols)}\n")
        f.write(f"Targets: {', '.join(TARGET_COLS)}\n")
        f.write(f"\nData split: Session-level (no leakage)\n")

        f.write("\n\nMODEL RESULTS\n")
        f.write("-" * 40 + "\n")

        for model_name, res in results.items():
            f.write(f"\n{model_name.upper()}\n")
            f.write(f"  Overall R2:   {res['overall']['R2']:.4f}\n")
            f.write(f"  Overall RMSE: {res['overall']['RMSE']:.4f}\n")
            f.write(f"  Overall MAE:  {res['overall']['MAE']:.4f}\n")
            f.write("\n  Per-Target Results:\n")
            for target, metrics in res['targets'].items():
                f.write(f"    {target:12s}: R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}\n")

        # Best model
        best_model = max(results.keys(), key=lambda m: results[m]['overall']['R2'])
        f.write(f"\n\nBEST MODEL: {best_model}\n")
        f.write(f"  R2 Score: {results[best_model]['overall']['R2']:.4f}\n")

        f.write("\n" + "=" * 60 + "\n")

    # Also save as JSON for programmatic access
    json_results = {
        'data': {
            'train_samples': len(train_df),
            'test_samples': len(test_df),
            'features': feature_cols,
            'targets': TARGET_COLS
        },
        'results': {}
    }

    for model_name, res in results.items():
        json_results['results'][model_name] = {
            'overall': res['overall'],
            'targets': res['targets']
        }
        if 'feature_importance' in res:
            json_results['results'][model_name]['feature_importance'] = res['feature_importance']

    with open(OUTPUT_DIR / 'training_results.json', 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"    Saved: training_report.txt")
    print(f"    Saved: training_results.json")


def main():
    print("\n" + "=" * 60)
    print("   EEG Cognitive State Prediction - Model Training")
    print("=" * 60)

    # Load data
    df, feature_cols = load_all_data()

    # Split with no data leakage
    train_df, test_df = session_split(df)

    # Prepare features
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = \
        prepare_features(train_df, test_df, feature_cols)

    # Train models
    results, predictions = train_models(
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled, feature_cols
    )

    # Generate visualizations
    plot_results(results, predictions, y_test)

    # Save report
    save_report(results, train_df, test_df, feature_cols)

    print("\n" + "=" * 60)
    print("   Training Complete!")
    print(f"   Output saved to: {OUTPUT_DIR.absolute()}")
    print("=" * 60 + "\n")

    # Print summary
    best_model = max(results.keys(), key=lambda m: results[m]['overall']['R2'])
    print(f"BEST MODEL: {best_model}")
    print(f"  R2:   {results[best_model]['overall']['R2']:.4f}")
    print(f"  RMSE: {results[best_model]['overall']['RMSE']:.4f}")
    print(f"  MAE:  {results[best_model]['overall']['MAE']:.4f}")


if __name__ == '__main__':
    main()
