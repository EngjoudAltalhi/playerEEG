from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.analysis.data_loader import load_all_sessions


MODEL_ARTIFACT_PATH = Path("model_output_comparison/selected_model_focus.joblib")
FOCUSED_THRESHOLD = 0.60
MODERATE_THRESHOLD = 0.45


@dataclass(frozen=True)
class PlayerAnalysisResult:
    player_id: str
    target: str
    n_samples: int
    n_sessions: int
    accuracy: float | None
    focused_count: int
    not_focused_count: int
    focus_ratio: float
    final_status: str
    mean_confidence: float | None
    mean_focus_probability: float | None
    readiness_label: str
    recommendations: list[str]
    prediction_counts: pd.DataFrame
    session_breakdown: pd.DataFrame
    prediction_trace: pd.DataFrame


def load_focus_artifact(model_path: Path | str = MODEL_ARTIFACT_PATH) -> dict[str, Any]:
    """Load the saved focus model artifact."""
    return joblib.load(model_path)


def load_focus_dataframe(artifact: dict[str, Any]) -> pd.DataFrame:
    """
    Load the dataset with the same preprocessing flags used by the saved model.
    """
    target = artifact["target"]
    feature_cols = artifact["feature_columns"]

    df, _ = load_all_sessions(
        temporal_features=artifact.get("temporal_features", True),
        session_normalize=artifact.get("session_normalize", True),
        target_cols=[target],
    )

    required_cols = feature_cols + [target, "player_id", "session_id"]
    return df.dropna(subset=required_cols).copy()


def get_available_players(df: pd.DataFrame) -> list[str]:
    """Return sorted, display-ready player IDs."""
    return sorted(df["player_id"].astype(str).unique())


def determine_final_status(focus_ratio: float) -> str:
    """Convert focused ratio into a dashboard status."""
    if focus_ratio >= FOCUSED_THRESHOLD:
        return "Focused"
    if focus_ratio >= MODERATE_THRESHOLD:
        return "Moderate"
    return "Not Focused"


def map_readiness_label(status: str) -> str:
    """Map focus status into a coaching-style readiness label."""
    return {
        "Focused": "Ready to Play",
        "Moderate": "Play with Caution",
        "Not Focused": "Needs Reset",
    }[status]


def get_recommendations(status: str) -> list[str]:
    """Provide practical, non-medical coaching recommendations."""
    if status == "Focused":
        return [
            "Player appears mentally ready to continue.",
            "Maintain the current pre-performance routine and pacing.",
            "Keep hydration and posture consistent.",
            "Avoid unnecessary distractions before the next block of play.",
        ]
    if status == "Moderate":
        return [
            "Player can continue, but a short reset is recommended.",
            "Reduce distractions and simplify in-game communication briefly.",
            "Use a 2-5 minute breathing or refocus routine before high-pressure play.",
            "Reassess after the next short session or round block.",
        ]
    return [
        "Pause high-pressure gameplay before the next competitive segment.",
        "Take a short break, hydrate, and mentally reset.",
        "Lower external distractions and re-enter play gradually.",
        "Recheck focus state before returning to demanding situations.",
    ]


def _build_prediction_trace(
    df_player: pd.DataFrame,
    y_pred: np.ndarray,
    y_true: np.ndarray | None,
    focus_probabilities: np.ndarray | None,
    predicted_confidence: np.ndarray | None,
) -> pd.DataFrame:
    trace = df_player[["session_id"]].copy().reset_index(drop=True)
    trace["sample_index"] = np.arange(len(trace))
    trace["predicted_label"] = y_pred.astype(int)
    if y_true is not None:
        trace["true_label"] = y_true.astype(int)
    if focus_probabilities is not None:
        trace["focus_probability"] = focus_probabilities
    if predicted_confidence is not None:
        trace["prediction_confidence"] = predicted_confidence
    return trace


def analyze_player(
    player_id: str,
    df: pd.DataFrame,
    artifact: dict[str, Any],
) -> PlayerAnalysisResult:
    """
    Run saved-model inference for one player and summarize the results.
    """
    model = artifact["model"]
    target = artifact["target"]
    threshold = float(artifact["threshold"])
    feature_cols = artifact["feature_columns"]

    df_player = df[df["player_id"].astype(str) == str(player_id)].copy()
    if df_player.empty:
        raise ValueError(f"No rows found for player '{player_id}'.")

    X = np.nan_to_num(df_player[feature_cols].to_numpy(dtype=float), nan=0.0)
    y_true = None
    accuracy = None
    if target in df_player.columns:
        y_true = (df_player[target].to_numpy(dtype=float) > threshold).astype(int)

    y_pred = model.predict(X).astype(int)

    focus_probabilities = None
    predicted_confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        focus_probabilities = probabilities[:, 1]
        predicted_confidence = np.where(y_pred == 1, probabilities[:, 1], probabilities[:, 0])
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        focus_probabilities = 1 / (1 + np.exp(-scores))
        predicted_confidence = np.where(y_pred == 1, focus_probabilities, 1 - focus_probabilities)

    if y_true is not None and len(y_true) == len(y_pred):
        accuracy = float((y_pred == y_true).mean())

    focused_count = int((y_pred == 1).sum())
    not_focused_count = int((y_pred == 0).sum())
    focus_ratio = float(np.mean(y_pred))
    final_status = determine_final_status(focus_ratio)

    prediction_counts = pd.DataFrame(
        {
            "Count": [focused_count, not_focused_count],
        },
        index=["Focused", "Not Focused"],
    )

    prediction_trace = _build_prediction_trace(
        df_player=df_player,
        y_pred=y_pred,
        y_true=y_true,
        focus_probabilities=focus_probabilities,
        predicted_confidence=predicted_confidence,
    )

    session_breakdown = (
        prediction_trace.groupby("session_id", as_index=False)
        .agg(
            samples=("predicted_label", "size"),
            focused_count=("predicted_label", "sum"),
            focus_ratio=("predicted_label", "mean"),
            mean_focus_probability=("focus_probability", "mean")
            if "focus_probability" in prediction_trace.columns
            else ("predicted_label", "mean"),
            mean_confidence=("prediction_confidence", "mean")
            if "prediction_confidence" in prediction_trace.columns
            else ("predicted_label", "mean"),
        )
        .sort_values("session_id")
        .reset_index(drop=True)
    )

    if y_true is not None:
        trace_with_accuracy = prediction_trace.copy()
        trace_with_accuracy["is_correct"] = (
            trace_with_accuracy["predicted_label"] == trace_with_accuracy["true_label"]
        ).astype(float)
        accuracy_by_session = (
            trace_with_accuracy.groupby("session_id", as_index=False)["is_correct"]
            .mean()
            .rename(columns={"is_correct": "accuracy"})
        )
        session_breakdown = session_breakdown.merge(accuracy_by_session, on="session_id", how="left")

    return PlayerAnalysisResult(
        player_id=str(player_id),
        target=target,
        n_samples=int(len(df_player)),
        n_sessions=int(df_player["session_id"].nunique()),
        accuracy=accuracy,
        focused_count=focused_count,
        not_focused_count=not_focused_count,
        focus_ratio=focus_ratio,
        final_status=final_status,
        mean_confidence=float(np.mean(predicted_confidence)) if predicted_confidence is not None else None,
        mean_focus_probability=float(np.mean(focus_probabilities))
        if focus_probabilities is not None
        else None,
        readiness_label=map_readiness_label(final_status),
        recommendations=get_recommendations(final_status),
        prediction_counts=prediction_counts,
        session_breakdown=session_breakdown,
        prediction_trace=prediction_trace,
    )
