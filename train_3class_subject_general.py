from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier


CSV_PATH = Path("training_recordings/model_features.csv")
OUTPUT_PATH = Path("training_recordings/focus_xgb_3class_subject_general.joblib")

BANDS = {"delta", "theta", "alpha", "beta", "gamma"}
TARGET_LABELS = ["focus", "medium", "not_focus"]


def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
        )),
    ])


def main():
    df = pd.read_csv(CSV_PATH)

    if "subject_id" not in df.columns:
        raise ValueError("subject_id column is required for subject-aware training.")

    df = df[df["label"].isin(TARGET_LABELS)].copy()

    feature_cols = [
        c for c in df.columns
        if "_" in c and c.split("_")[-1] in BANDS
    ]

    if not feature_cols:
        raise ValueError("No bandpower feature columns found.")

    df = df.dropna(subset=feature_cols + ["label", "subject_id"]).copy()

    print("\n=== Dataset ===")
    print("Rows:", len(df))
    print("\nCounts by subject/label:")
    print(pd.crosstab(df["subject_id"], df["label"]))
    print("\nFeature count:", len(feature_cols))

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    groups = df["subject_id"].astype(str).to_numpy()

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"].astype(str))

    print("\nClass names:", list(encoder.classes_))

    # ------------------------------------------------------------------
    # 1) Random split: useful only as a quick sanity check.
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    random_model = build_model()
    random_model.fit(X_train, y_train)
    y_pred = random_model.predict(X_test)

    print("\n=== Random split sanity check ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Weighted F1:", round(f1_score(y_test, y_pred, average="weighted"), 4))
    print(classification_report(y_test, y_pred, target_names=encoder.classes_, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # ------------------------------------------------------------------
    # 2) Leave-one-subject-out: this is the important generalization test.
    # ------------------------------------------------------------------
    logo = LeaveOneGroupOut()
    logo_results = []

    print("\n=== Leave-One-Subject-Out evaluation ===")

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), start=1):
        test_subject = sorted(set(groups[test_idx]))[0]

        model = build_model()
        model.fit(X.iloc[train_idx], y[train_idx])

        pred = model.predict(X.iloc[test_idx])

        acc = accuracy_score(y[test_idx], pred)
        f1 = f1_score(y[test_idx], pred, average="weighted")

        print("\n" + "-" * 80)
        print(f"Fold {fold}: train on other subject(s), test on {test_subject}")
        print("Accuracy:", round(acc, 4))
        print("Weighted F1:", round(f1, 4))
        print(classification_report(y[test_idx], pred, target_names=encoder.classes_, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y[test_idx], pred))

        logo_results.append({
            "test_subject": test_subject,
            "accuracy": float(acc),
            "weighted_f1": float(f1),
        })

    mean_logo_acc = float(np.mean([r["accuracy"] for r in logo_results]))
    mean_logo_f1 = float(np.mean([r["weighted_f1"] for r in logo_results]))

    print("\n=== LOSO Summary ===")
    print("Mean accuracy:", round(mean_logo_acc, 4))
    print("Mean weighted F1:", round(mean_logo_f1, 4))

    # ------------------------------------------------------------------
    # 3) Final deployment model: train on all available subjects.
    # ------------------------------------------------------------------
    final_model = build_model()
    final_model.fit(X, y)

    artifact = {
        "model": final_model,
        "model_name": "xgboost_3class_subject_general",
        "feature_cols": feature_cols,
        "feature_columns": feature_cols,
        "class_names": list(encoder.classes_),
        "labels": list(encoder.classes_),
        "label_encoder": encoder,
        "subjects": sorted(df["subject_id"].astype(str).unique().tolist()),
        "metrics": {
            "random_split_accuracy": float(accuracy_score(y_test, y_pred)),
            "random_split_weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
            "loso_mean_accuracy": mean_logo_acc,
            "loso_mean_weighted_f1": mean_logo_f1,
            "loso_folds": logo_results,
        },
        "raw_max_abs_threshold": 100000.0,
        "excluded_channels": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": (
            "Two-subject 3-class EEG focus model. Uses 8 channels and 40 bandpower "
            "features. Includes StandardScaler inside the model pipeline."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, OUTPUT_PATH)

    print("\nSaved artifact to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
