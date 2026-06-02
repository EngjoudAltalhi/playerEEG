"""XGBoost trainer for the PlayerEEG real-time focus pipeline.

Trains a 3-class focus classifier (focus / medium / not_focus) on the
bandpower feature CSV produced by ``eeg_focus_pipeline_fixed.py`` and
saves a self-describing joblib artifact that downstream real-time code
(see ``focus_realtime_predictor.py``) can load without any guesswork.

The artifact contains every piece of information the predictor needs:
the trained XGBoost model, the exact ``feature_cols`` order, the class
names, the label encoder, the artifact threshold used for filtering,
the creation timestamp, and the training metrics.

It can also be used as a CLI:

    python3 focus_xgboost_trainer.py \
        --csv training_recordings/model_features.csv \
        --threshold 60000
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


ELECTRODE_NAMES = ["FP2", "F4", "FP1", "F3", "CP4", "P2", "P1", "CP3"]

BANDS = ("delta", "theta", "alpha", "beta", "gamma")

CLASS_NAMES = ("focus", "medium", "not_focus")

DEFAULT_CSV_PATH = Path("training_recordings/model_features.csv")
DEFAULT_MODEL_PATH = Path("training_recordings/focus_xgb_3class_now.joblib")
DEFAULT_ARTIFACT_THRESHOLD = 60_000.0


@dataclass
class FilterReport:
    """Summary of the row filtering performed before training."""

    threshold: float
    total_rows: int = 0
    dropped_missing_label: int = 0
    dropped_missing_raw_max_abs: int = 0
    dropped_above_threshold: int = 0
    dropped_missing_features: int = 0
    rows_remaining: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    excluded_channels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "total_rows": self.total_rows,
            "dropped_missing_label": self.dropped_missing_label,
            "dropped_missing_raw_max_abs": self.dropped_missing_raw_max_abs,
            "dropped_above_threshold": self.dropped_above_threshold,
            "dropped_missing_features": self.dropped_missing_features,
            "rows_remaining": self.rows_remaining,
            "class_counts": dict(self.class_counts),
            "warnings": list(self.warnings),
            "excluded_channels": list(self.excluded_channels),
        }


@dataclass
class TrainingResult:
    """Everything produced by a training run."""

    model: XGBClassifier
    feature_cols: list[str]
    class_names: list[str]
    label_encoder: LabelEncoder
    threshold: float
    metrics: dict[str, Any]
    filter_report: FilterReport
    importances: list[tuple[str, float]]
    created_utc: str
    excluded_channels: list[str] = field(default_factory=list)
    artifact_path: Path | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_feature_columns(
    df: pd.DataFrame,
    excluded_channels: list[str] | None = None,
) -> list[str]:
    """Return all bandpower feature columns in deterministic electrode order.

    ``excluded_channels`` (e.g. ``["CP4"]``) drops every ``<electrode>_*``
    column for the named electrodes.
    """

    excluded = {c for c in (excluded_channels or []) if c}

    cols: list[str] = []
    for electrode in ELECTRODE_NAMES:
        if electrode in excluded:
            continue
        for band in BANDS:
            name = f"{electrode}_{band}"
            if name in df.columns:
                cols.append(name)

    if not cols:
        def _allowed(col: str) -> bool:
            if not any(col.endswith(f"_{b}") for b in BANDS):
                return False
            return not any(col.startswith(f"{ex}_") for ex in excluded)

        cols = [c for c in df.columns if _allowed(c)]
    return cols


def load_features(csv_path: Path | str) -> pd.DataFrame:
    """Load the bandpower feature CSV from disk."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find features CSV at {path}. Record training data first."
        )
    return pd.read_csv(path)


def filter_features(
    df: pd.DataFrame,
    threshold: float = DEFAULT_ARTIFACT_THRESHOLD,
    feature_cols: list[str] | None = None,
    excluded_channels: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], FilterReport]:
    """Apply the quality filtering described in the spec.

    Returns ``(clean_df, feature_cols, report)``.
    """

    excluded = list(excluded_channels or [])

    if feature_cols is None:
        feature_cols = get_feature_columns(df, excluded_channels=excluded)

    report = FilterReport(
        threshold=float(threshold),
        total_rows=int(len(df)),
        excluded_channels=excluded,
    )
    work = df.copy()

    missing_label_mask = work["label"].isna() | (work["label"].astype(str).str.strip() == "")
    report.dropped_missing_label = int(missing_label_mask.sum())
    work = work.loc[~missing_label_mask]

    if "raw_max_abs" not in work.columns:
        raise RuntimeError(
            "CSV is missing the 'raw_max_abs' quality column required for filtering."
        )

    missing_raw_mask = work["raw_max_abs"].isna()
    report.dropped_missing_raw_max_abs = int(missing_raw_mask.sum())
    work = work.loc[~missing_raw_mask]

    above_threshold_mask = work["raw_max_abs"].astype(float) >= float(threshold)
    report.dropped_above_threshold = int(above_threshold_mask.sum())
    work = work.loc[~above_threshold_mask]

    missing_features = ~work[feature_cols].notna().all(axis=1)
    report.dropped_missing_features = int(missing_features.sum())
    work = work.loc[~missing_features]

    work = work.reset_index(drop=True)
    report.rows_remaining = int(len(work))

    if not work.empty:
        counts = work["label"].astype(str).value_counts().to_dict()
        report.class_counts = {str(k): int(v) for k, v in counts.items()}
    else:
        report.class_counts = {}

    for cls in CLASS_NAMES:
        if cls not in report.class_counts:
            report.warnings.append(
                f"Class '{cls}' has no usable rows after filtering."
            )
        elif report.class_counts[cls] < 5:
            report.warnings.append(
                f"Class '{cls}' has very few samples after filtering "
                f"({report.class_counts[cls]})."
            )

    if report.rows_remaining == 0:
        report.warnings.append(
            "No rows left after filtering. Lower the artifact threshold or "
            "record more training data."
        )

    return work, feature_cols, report


def _safe_train_test_split(
    X: pd.DataFrame, y_encoded: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, bool]:
    """Train/test split that falls back gracefully on tiny datasets."""

    n_classes = len(np.unique(y_encoded))
    stratify = y_encoded if n_classes > 1 and len(y_encoded) >= 2 * n_classes else None

    if len(y_encoded) < max(4, n_classes * 2):
        return X, X, y_encoded, y_encoded, True

    test_size = 0.25
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=test_size,
            random_state=42,
            stratify=stratify,
        )
        return X_train, X_test, y_train, y_test, False
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=test_size,
            random_state=42,
            stratify=None,
        )
        return X_train, X_test, y_train, y_test, False


def train_focus_model(
    df: pd.DataFrame,
    threshold: float = DEFAULT_ARTIFACT_THRESHOLD,
    excluded_channels: list[str] | None = None,
) -> TrainingResult:
    """Train an XGBoost classifier on the given features dataframe."""

    excluded = list(excluded_channels or [])

    feature_cols = get_feature_columns(df, excluded_channels=excluded)
    if not feature_cols:
        raise RuntimeError(
            "No bandpower feature columns were found in the CSV "
            "(expected columns ending with _delta/_theta/_alpha/_beta/_gamma). "
            "Check that you have not excluded every electrode."
        )

    clean_df, feature_cols, report = filter_features(
        df,
        threshold=threshold,
        feature_cols=feature_cols,
        excluded_channels=excluded,
    )

    if clean_df.empty:
        raise RuntimeError(
            "After filtering, no rows remain to train on. "
            "Loosen the threshold or record more data."
        )

    labels = clean_df["label"].astype(str).to_numpy()
    unique_classes = sorted(set(labels))
    if len(unique_classes) < 2:
        raise RuntimeError(
            "Need at least 2 distinct classes to train. "
            f"Only found: {unique_classes}."
        )

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(labels)
    class_names = encoder.classes_.tolist()

    X = clean_df[feature_cols].astype(float)

    X_train, X_test, y_train, y_test, used_full_for_eval = _safe_train_test_split(
        X, y_encoded
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob" if len(class_names) > 2 else "binary:logistic",
        eval_metric="mlogloss" if len(class_names) > 2 else "logloss",
        num_class=len(class_names) if len(class_names) > 2 else None,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    pred_labels = encoder.inverse_transform(preds)
    true_labels = encoder.inverse_transform(y_test)

    acc = float(accuracy_score(true_labels, pred_labels))
    report_dict = classification_report(
        true_labels,
        pred_labels,
        labels=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(true_labels, pred_labels, labels=class_names).tolist()

    importance_pairs: list[tuple[str, float]] = []
    try:
        booster = model.get_booster()
        score = booster.get_score(importance_type="gain")
        for idx, col in enumerate(feature_cols):
            value = score.get(col)
            if value is None:
                value = score.get(f"f{idx}", 0.0)
            importance_pairs.append((col, float(value)))
        if not any(v > 0 for _, v in importance_pairs):
            fallback = getattr(model, "feature_importances_", None)
            if fallback is not None:
                importance_pairs = [
                    (col, float(val)) for col, val in zip(feature_cols, fallback)
                ]
    except Exception:
        importance_pairs = [(c, 0.0) for c in feature_cols]
    importance_pairs.sort(key=lambda pair: pair[1], reverse=True)

    metrics: dict[str, Any] = {
        "accuracy": acc,
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "confusion_matrix_labels": class_names,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "evaluated_on_training_data": bool(used_full_for_eval),
    }

    return TrainingResult(
        model=model,
        feature_cols=list(feature_cols),
        class_names=list(class_names),
        label_encoder=encoder,
        threshold=float(threshold),
        metrics=metrics,
        filter_report=report,
        importances=importance_pairs,
        created_utc=utc_now(),
        excluded_channels=excluded,
    )


def save_artifact(
    result: TrainingResult,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Persist the trained artifact to disk."""

    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": result.model,
        "feature_cols": list(result.feature_cols),
        "class_names": list(result.class_names),
        "label_encoder": result.label_encoder,
        "label_mapping": {
            int(idx): str(name)
            for idx, name in enumerate(result.label_encoder.classes_)
        },
        "raw_max_abs_threshold": float(result.threshold),
        "created_utc": result.created_utc,
        "metrics": result.metrics,
        "filter_report": result.filter_report.to_dict(),
        "feature_importances": [
            {"feature": name, "gain": gain} for name, gain in result.importances
        ],
        "electrode_names": list(ELECTRODE_NAMES),
        "bands": list(BANDS),
        "excluded_channels": list(result.excluded_channels),
        "active_channels": [
            e for e in ELECTRODE_NAMES if e not in set(result.excluded_channels)
        ],
        "model_kind": "XGBClassifier",
    }
    joblib.dump(payload, path)
    result.artifact_path = path
    return path


def load_artifact(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load a saved artifact, raising a clear error if missing."""

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. "
            "Train one first with focus_xgboost_trainer.py."
        )
    return joblib.load(path)


def _print_summary(result: TrainingResult) -> None:
    rep = result.filter_report
    print("\n=== Filter Report ===")
    excluded_text = ", ".join(result.excluded_channels) or "(none)"
    print(f"Excluded channels:                {excluded_text}")
    print(f"Total rows in CSV:                {rep.total_rows}")
    print(f"Dropped (missing label):          {rep.dropped_missing_label}")
    print(f"Dropped (missing raw_max_abs):    {rep.dropped_missing_raw_max_abs}")
    print(
        f"Dropped (raw_max_abs >= {int(rep.threshold)}): "
        f"{rep.dropped_above_threshold}"
    )
    print(f"Dropped (missing feature values): {rep.dropped_missing_features}")
    print(f"Rows remaining:                   {rep.rows_remaining}")
    print("Class distribution after filtering:")
    if rep.class_counts:
        for cls, count in rep.class_counts.items():
            print(f"  {cls:<12s} {count}")
    else:
        print("  (empty)")

    for warning in rep.warnings:
        print(f"WARNING: {warning}")

    print("\n=== Training Metrics ===")
    print(f"Accuracy: {result.metrics['accuracy']:.3f}")
    if result.metrics.get("evaluated_on_training_data"):
        print(
            "Note: dataset was too small for a held-out split, "
            "so metrics were computed on the training rows themselves."
        )

    print("\nClassification report:")
    print(
        json.dumps(
            result.metrics["classification_report"],
            indent=2,
            default=float,
        )
    )

    print("\nConfusion matrix")
    print("Labels:", result.metrics["confusion_matrix_labels"])
    for row in result.metrics["confusion_matrix"]:
        print(row)

    print("\nTop 20 feature importances (gain):")
    for name, gain in result.importances[:20]:
        print(f"  {name:<14s} {gain:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the focus XGBoost classifier on bandpower features."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Path to the features CSV (default: training_recordings/model_features.csv).",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to write the trained joblib artifact.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_ARTIFACT_THRESHOLD,
        help="raw_max_abs artifact threshold (default: 60000).",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        choices=list(ELECTRODE_NAMES),
        metavar="ELECTRODE",
        help=(
            "Electrode names to exclude from training (e.g. --exclude CP4). "
            "Their bandpower features will be dropped from the feature set. "
            "The same exclusion is enforced at live prediction time."
        ),
    )
    args = parser.parse_args()

    df = load_features(args.csv)
    result = train_focus_model(
        df,
        threshold=args.threshold,
        excluded_channels=args.exclude,
    )
    path = save_artifact(result, model_path=args.model_out)

    _print_summary(result)

    print(f"\nSaved trained artifact to: {path}")


if __name__ == "__main__":
    main()
