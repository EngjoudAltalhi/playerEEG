"""
EEG Classification Model Comparison
-----------------------------------
Compares exactly three classifiers on EEG cognitive-state prediction:
1) RandomForestClassifier
2) SVC
3) XGBClassifier

The script reuses the shared project data pipeline in data_loader.py and
evaluates models with cross-validation (GroupKFold by player when available,
otherwise StratifiedKFold). Labels are binarized per fold using a training-fold
median threshold to avoid leakage.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_loader import ALL_TARGETS, load_all_sessions

# Avoid GUI backend/font cache issues in headless or sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".mplconfig").resolve()))
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "xgboost is required for compare_models.py. "
        "Install with: pip install xgboost"
    ) from exc


OUTPUT_DIR = Path("model_output_comparison")
SEED = 42


def load_data_for_target(
    target: str,
    temporal_features: bool = True,
    session_normalize: bool = True,
    max_samples: int = 12000,
) -> Tuple[pd.DataFrame, List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load data and return features, target values, and grouping IDs."""
    df, feature_cols = load_all_sessions(
        temporal_features=temporal_features,
        session_normalize=session_normalize,
        target_cols=[target],
    )

    required_cols = feature_cols + [target, "player_id", "session_id"]
    df = df.dropna(subset=required_cols).copy()

    if max_samples and len(df) > max_samples:
        counts = df["player_id"].value_counts(normalize=True)
        sampled_parts = []
        for player_id, frac in counts.items():
            player_df = df[df["player_id"] == player_id]
            n_take = max(1, int(round(frac * max_samples)))
            n_take = min(n_take, len(player_df))
            sampled_parts.append(player_df.sample(n=n_take, random_state=SEED))
        df = pd.concat(sampled_parts, ignore_index=True)

    X = np.nan_to_num(df[feature_cols].to_numpy(dtype=float), nan=0.0)
    y_cont = np.nan_to_num(df[target].to_numpy(dtype=float), nan=0.0)
    groups = df["player_id"].astype(str).to_numpy()

    return df, feature_cols, X, y_cont, groups


def get_cv_splits(
    y_cont: np.ndarray,
    groups: np.ndarray,
    max_splits: int = 3,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    """Build CV splits with group-awareness when possible."""
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 3:
        n_splits = min(max_splits, len(unique_groups))
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(np.zeros(len(y_cont)), groups=groups))
        return splits, f"GroupKFold(n_splits={n_splits}, group=player_id)"

    # Fallback when grouping is not possible (rare for this dataset).
    y_proxy = (y_cont > np.median(y_cont)).astype(int)
    class_counts = np.bincount(y_proxy, minlength=2)
    n_splits = min(max_splits, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Not enough class balance for stratified CV.")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    splits = list(splitter.split(np.zeros(len(y_cont)), y_proxy))
    return splits, f"StratifiedKFold(n_splits={n_splits})"


def create_models() -> Dict[str, object]:
    """Create the three required model pipelines."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        C=1.0,
                        kernel="linear",
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def evaluate_model_cv(
    model_name: str,
    model: object,
    X: np.ndarray,
    y_cont: np.ndarray,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict:
    """Run fold-by-fold evaluation with train-fold median binarization."""
    fold_rows = []
    cm_total = np.zeros((2, 2), dtype=int)
    fold_thresholds = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train_cont = y_cont[train_idx]
        y_val_cont = y_cont[val_idx]

        threshold = float(np.median(y_train_cont))
        y_train = (y_train_cont > threshold).astype(int)
        y_val = (y_val_cont > threshold).astype(int)
        fold_thresholds.append(threshold)

        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            # This fold is not informative for binary metrics.
            continue

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val).astype(int)

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_val)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_val)
        else:
            y_score = y_pred

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        auc = roc_auc_score(y_val, y_score)
        cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
        cm_total += cm

        fold_rows.append(
            {
                "fold": fold_idx,
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "roc_auc": float(auc),
                "threshold": threshold,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )

    if not fold_rows:
        raise RuntimeError(f"No valid CV folds available for {model_name}.")

    fold_df = pd.DataFrame(fold_rows)
    metric_summary = {
        metric: {
            "mean": float(fold_df[metric].mean()),
            "std": float(fold_df[metric].std(ddof=0)),
        }
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]
    }

    return {
        "model_name": model_name,
        "fold_metrics": fold_rows,
        "metric_summary": metric_summary,
        "confusion_matrix_sum": cm_total.tolist(),
        "threshold_mean": float(np.mean(fold_thresholds)),
        "n_evaluated_folds": int(len(fold_rows)),
    }


def plot_confusion_matrices(target: str, model_results: Dict[str, Dict], out_dir: Path) -> None:
    """Save one confusion matrix image per model."""
    for model_name, result in model_results.items():
        cm = np.array(result["confusion_matrix_sum"], dtype=int)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Pred Low", "Pred High"],
            yticklabels=["True Low", "True High"],
            title=f"{model_name} - {target} (CV Confusion Matrix Sum)",
            ylabel="True label",
            xlabel="Predicted label",
        )

        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

        fig.tight_layout()
        fig.savefig(out_dir / f"confusion_matrix_{target.lower()}_{model_name.lower()}.png", dpi=150)
        plt.close(fig)


def select_best_f1_model(model_results: Dict[str, Dict]) -> str:
    """Pick best model by F1 mean (primary), then ROC-AUC, then Accuracy."""
    def ranking_key(item: Tuple[str, Dict]) -> Tuple[float, float, float]:
        _, result = item
        summary = result["metric_summary"]
        return (
            summary["f1"]["mean"],
            summary["roc_auc"]["mean"],
            summary["accuracy"]["mean"],
        )

    return max(model_results.items(), key=ranking_key)[0]


def select_preferred_deployment_model(model_results: Dict[str, Dict]) -> str:
    """
    Pick deployment model by discrimination and stability:
    1) Higher ROC-AUC mean
    2) Lower ROC-AUC std
    3) Higher F1 mean

    This favors probability-quality for downstream decision support.
    """

    def ranking_key(item: Tuple[str, Dict]) -> Tuple[float, float, float]:
        _, result = item
        summary = result["metric_summary"]
        return (
            summary["roc_auc"]["mean"],
            -summary["roc_auc"]["std"],
            summary["f1"]["mean"],
        )

    return max(model_results.items(), key=ranking_key)[0]


def train_and_save_best_model(
    selected_model_name: str,
    target: str,
    X: np.ndarray,
    y_cont: np.ndarray,
    feature_cols: List[str],
    out_dir: Path,
    temporal_features: bool,
    session_normalize: bool,
) -> Path:
    """Retrain selected model on full data and save model bundle."""
    threshold = float(np.median(y_cont))
    y_bin = (y_cont > threshold).astype(int)
    selected_model = create_models()[selected_model_name]
    selected_model.fit(X, y_bin)

    artifact = {
        "model": selected_model,
        "target": target,
        "threshold": threshold,
        "feature_columns": feature_cols,
        "label_definition": "1 if target_value > threshold else 0",
        "temporal_features": temporal_features,
        "session_normalize": session_normalize,
    }

    model_path = out_dir / f"selected_model_{target.lower()}.joblib"
    joblib.dump(artifact, model_path)
    return model_path


def run_comparison_for_target(
    target: str,
    temporal_features: bool,
    session_normalize: bool,
    max_samples: int,
    out_dir: Path,
) -> Dict:
    """Run full model comparison for one target."""
    print(f"\n=== Comparing models for target: {target} ===")
    df, feature_cols, X, y_cont, groups = load_data_for_target(
        target=target,
        temporal_features=temporal_features,
        session_normalize=session_normalize,
        max_samples=max_samples,
    )
    print(f"Samples: {len(df):,} | Features: {len(feature_cols)} | Players: {df['player_id'].nunique()}")

    cv_splits, cv_desc = get_cv_splits(y_cont, groups)
    print(f"Validation strategy: {cv_desc}")

    model_results = {}
    for model_name, model in create_models().items():
        print(f"  -> Evaluating {model_name}")
        model_results[model_name] = evaluate_model_cv(model_name, model, X, y_cont, cv_splits)

    best_f1_model = select_best_f1_model(model_results)
    deployment_model = select_preferred_deployment_model(model_results)
    selected_model_path = train_and_save_best_model(
        selected_model_name=deployment_model,
        target=target,
        X=X,
        y_cont=y_cont,
        feature_cols=feature_cols,
        out_dir=out_dir,
        temporal_features=temporal_features,
        session_normalize=session_normalize,
    )
    plot_confusion_matrices(target, model_results, out_dir)

    print(f"Best F1 model for {target}: {best_f1_model}")
    print(f"Preferred deployment model for {target}: {deployment_model}")

    return {
        "target": target,
        "validation": cv_desc,
        "data_summary": {
            "samples": int(len(df)),
            "features": int(len(feature_cols)),
            "players": int(df["player_id"].nunique()),
            "sessions": int(df["session_id"].nunique()),
            "max_samples_cap": int(max_samples) if max_samples else 0,
        },
        "model_results": model_results,
        "best_f1_model": best_f1_model,
        "preferred_deployment_model": deployment_model,
        "selected_model_path": str(selected_model_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare EEG classifiers.")
    parser.add_argument("--target", type=str, default="Focus", choices=ALL_TARGETS)
    parser.add_argument(
        "--all-targets",
        action="store_true",
        help="Run comparison for all available targets.",
    )
    parser.add_argument(
        "--no-temporal-features",
        action="store_true",
        help="Disable rolling mean/std features.",
    )
    parser.add_argument(
        "--no-session-normalize",
        action="store_true",
        help="Disable per-session normalization in data_loader.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=12000,
        help="Cap samples per target for faster, reproducible CV (0 disables cap).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    temporal_features = not args.no_temporal_features
    session_normalize = not args.no_session_normalize
    targets = list(ALL_TARGETS) if args.all_targets else [args.target]

    all_results = {}
    summary_rows = []

    for target in targets:
        target_result = run_comparison_for_target(
            target=target,
            temporal_features=temporal_features,
            session_normalize=session_normalize,
            max_samples=args.max_samples,
            out_dir=OUTPUT_DIR,
        )
        all_results[target] = target_result

        for model_name, result in target_result["model_results"].items():
            summary = result["metric_summary"]
            summary_rows.append(
                {
                    "target": target,
                    "model": model_name,
                    "accuracy_mean": summary["accuracy"]["mean"],
                    "accuracy_std": summary["accuracy"]["std"],
                    "precision_mean": summary["precision"]["mean"],
                    "precision_std": summary["precision"]["std"],
                    "recall_mean": summary["recall"]["mean"],
                    "recall_std": summary["recall"]["std"],
                    "f1_mean": summary["f1"]["mean"],
                    "f1_std": summary["f1"]["std"],
                    "roc_auc_mean": summary["roc_auc"]["mean"],
                    "roc_auc_std": summary["roc_auc"]["std"],
                    "best_f1_model_for_target": target_result["best_f1_model"],
                    "preferred_deployment_model_for_target": target_result[
                        "preferred_deployment_model"
                    ],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = OUTPUT_DIR / "results_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    summary_json = OUTPUT_DIR / "model_comparison.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n=== Comparison complete ===")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {summary_json}")


if __name__ == "__main__":
    main()
