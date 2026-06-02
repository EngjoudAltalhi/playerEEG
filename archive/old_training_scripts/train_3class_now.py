from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


CSV_PATH = Path("training_recordings/model_features.csv")
OUTPUT_PATH = Path("training_recordings/focus_xgb_3class_now.joblib")

TARGET_LABELS = ["focus", "medium", "not_focus"]
BANDS = {"delta", "theta", "alpha", "beta", "gamma"}


def main():
    df = pd.read_csv(CSV_PATH)
    df = df[df["label"].isin(TARGET_LABELS)].copy()

    feature_cols_all = [
        c for c in df.columns
        if "_" in c and c.split("_")[-1] in BANDS
    ]

    # نستخدم فقط الأعمدة المشتركة السليمة بين الثلاث فئات
    feature_cols = [c for c in feature_cols_all if not df[c].isna().any()]

    print("\n=== Dataset ===")
    print("Rows:", len(df))
    print("\nLabels:")
    print(df["label"].value_counts())
    print("\nAll bandpower features:", len(feature_cols_all))
    print("Usable common features:", len(feature_cols))
    print(feature_cols)

    if len(feature_cols) == 0:
        raise ValueError("No usable common feature columns found.")

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=float)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print("\n=== Result ===")
    print("Accuracy:", round(acc, 4))
    print("Weighted F1:", round(f1, 4))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_,
        zero_division=0,
    ))

    print("\nConfusion matrix:")
    print("Labels:", list(encoder.classes_))
    print(confusion_matrix(y_test, y_pred))

    artifact = {
        "model": model,
        "model_name": "xgboost_3class_now",
        "feature_cols": feature_cols,
        "feature_columns": feature_cols,
        "class_names": list(encoder.classes_),
        "labels": list(encoder.classes_),
        "label_encoder": encoder,
        "metrics": {
            "accuracy": float(acc),
            "weighted_f1": float(f1),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": "Temporary 3-class model trained using only common non-NaN features.",
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, OUTPUT_PATH)

    print("\nSaved artifact to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
