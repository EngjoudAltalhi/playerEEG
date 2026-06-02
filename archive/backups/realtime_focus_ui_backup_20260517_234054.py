"""Reusable Streamlit components for the real-time focus pipeline.

This module is the single source of truth for the real-time XGBoost
focus UI. Both ``app.py`` (the main dashboard, recommended entry point)
and the backup ``streamlit_focus_app.py`` import from here so the UI is
defined once and behaves identically in both places.

Public helpers (suitable for direct import):

* ``render_realtime_focus_page`` — the full page (dataset, training,
  live prediction, IMU launch) intended to be called from ``app.py``.
* ``render_model_training_panel`` — train/retrain XGBoost + show
  accuracy, classification report, confusion matrix, importances.
* ``render_live_prediction_panel`` — drive a 1-minute live session via
  ``focus_realtime_predictor.LiveFocusPredictor`` and render the final
  report.
* ``render_imu_panel`` — non-blocking launcher for
  ``imu_head_visualizer.py``.

All of these reuse :mod:`focus_xgboost_trainer` and
:mod:`focus_realtime_predictor` — no logic is duplicated.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from focus_xgboost_trainer import (
    BANDS,
    DEFAULT_ARTIFACT_THRESHOLD,
    DEFAULT_CSV_PATH,
    DEFAULT_MODEL_PATH,
    ELECTRODE_NAMES,
    filter_features,
    get_feature_columns,
    load_artifact,
    load_features,
    save_artifact,
    train_focus_model,
)

DEFAULT_SERIAL_PORT = "/dev/cu.usbmodemFX2348N1"
DEFAULT_IMU_VISUALIZER_SCRIPT = Path(__file__).resolve().parent / "imu_head_visualizer.py"

CLASS_DISPLAY = {
    "focus": "Focus",
    "medium": "Medium",
    "not_focus": "Not Focus",
}


# ---------------------------------------------------------------------------
# Small private helpers
# ---------------------------------------------------------------------------


def _format_class(label: str | None) -> str:
    if label is None:
        return "—"
    return CLASS_DISPLAY.get(label, label.replace("_", " ").title())


def _class_color(label: str | None) -> str:
    if label == "focus":
        return "#22c55e"
    if label == "medium":
        return "#facc15"
    if label == "not_focus":
        return "#ef4444"
    return "#94a3b8"


def _safe_load_dataframe(csv_path: Path) -> pd.DataFrame | None:
    if not csv_path.exists():
        st.error(
            f"Could not find the training CSV at `{csv_path}`. "
            "Record training data with `eeg_focus_pipeline_fixed.py` first."
        )
        return None
    try:
        return load_features(csv_path)
    except Exception as exc:
        st.error(f"Failed to load `{csv_path}`: {type(exc).__name__}: {exc}")
        return None


def _safe_load_artifact(model_path: Path, *, warn: bool = True) -> dict[str, Any] | None:
    if not model_path.exists():
        if warn:
            st.warning(
                f"No trained model found at `{model_path}`. "
                "Train one from the **Train XGBoost** tab first."
            )
        return None
    try:
        return load_artifact(model_path)
    except Exception as exc:
        st.error(
            f"Failed to load model artifact at `{model_path}`: "
            f"{type(exc).__name__}: {exc}"
        )
        return None


def _confusion_matrix_figure(
    cm: list[list[int]], class_names: list[str]
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.5, 4.0), dpi=120)
    cm_arr = np.asarray(cm)
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                int(cm_arr[i, j]),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black",
                fontsize=10,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_realtime_focus_sidebar(
    *,
    csv_path: Path | None = None,
    model_path: Path | None = None,
    default_threshold: float = DEFAULT_ARTIFACT_THRESHOLD,
    default_serial_port: str = DEFAULT_SERIAL_PORT,
    default_window_seconds: int = 5,
    default_minutes: float = 1.0,
    default_channels: int = 8,
    key_prefix: str = "rtfocus",
) -> dict[str, Any]:
    """Render the sidebar controls for the real-time focus page.

    Returns a settings dict consumed by the other render_* helpers.
    """

    csv_default = str(csv_path or DEFAULT_CSV_PATH)
    model_default = str(model_path or DEFAULT_MODEL_PATH)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-eyebrow">Real-Time Focus</div>
                <div class="sidebar-copy">
                    Settings for the XGBoost training data, model artifact,
                    and the live 1-minute Knight Board session.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Dataset & model paths", expanded=False):
            csv_text = st.text_input(
                "Training features CSV",
                value=csv_default,
                key=f"{key_prefix}_csv_path",
            )
            model_text = st.text_input(
                "Model artifact path",
                value=model_default,
                key=f"{key_prefix}_model_path",
            )

        threshold = float(
            st.number_input(
                "Artifact threshold (raw_max_abs <)",
                min_value=1_000.0,
                max_value=500_000.0,
                value=float(default_threshold),
                step=1_000.0,
                key=f"{key_prefix}_threshold",
            )
        )

        st.markdown("---")
        st.markdown("**Live session**")
        serial_port = st.text_input(
            "Serial port",
            value=default_serial_port,
            key=f"{key_prefix}_serial_port",
        )
        window_seconds = int(
            st.number_input(
                "Window size (seconds)",
                min_value=1,
                max_value=30,
                value=int(default_window_seconds),
                step=1,
                key=f"{key_prefix}_window_seconds",
            )
        )
        minutes = float(
            st.number_input(
                "Duration (minutes)",
                min_value=0.25,
                max_value=10.0,
                value=float(default_minutes),
                step=0.25,
                key=f"{key_prefix}_minutes",
            )
        )
        num_channels = int(
            st.number_input(
                "Channels",
                min_value=1,
                max_value=len(ELECTRODE_NAMES),
                value=int(default_channels),
                step=1,
                key=f"{key_prefix}_channels",
            )
        )

        excluded_channels = st.multiselect(
            "Exclude channels",
            options=list(ELECTRODE_NAMES),
            default=[],
            key=f"{key_prefix}_excluded_channels",
            help=(
                "Drop bandpower features for these electrodes from BOTH "
                "training and live prediction. Useful when an electrode "
                "(e.g. CP4) has bad contact and keeps triggering "
                "rail_saturation / above_artifact_threshold rejections. "
                "You must retrain the model after changing this."
            ),
        )

    return {
        "csv_path": Path(csv_text),
        "model_path": Path(model_text),
        "threshold": threshold,
        "serial_port": serial_port,
        "window_seconds": window_seconds,
        "minutes": minutes,
        "num_channels": num_channels,
        "excluded_channels": list(excluded_channels),
    }


# ---------------------------------------------------------------------------
# Section A — dataset & model status
# ---------------------------------------------------------------------------


def _format_excluded(excluded: list[str] | None) -> str:
    if not excluded:
        return "(none)"
    return ", ".join(excluded)


def render_dataset_status_panel(
    *,
    threshold: float,
    csv_path: Path,
    excluded_channels: list[str] | None = None,
) -> pd.DataFrame | None:
    """Show dataset overview, filter preview, and class distribution."""

    st.markdown("### Dataset overview")
    st.caption(
        "Bandpower features extracted from 5-second EEG windows. "
        "Quality filtering below mirrors what the trainer applies."
    )

    df = _safe_load_dataframe(csv_path)
    if df is None:
        return None

    excluded = list(excluded_channels or [])
    feature_cols = get_feature_columns(df, excluded_channels=excluded)
    metrics_cols = st.columns(4)
    metrics_cols[0].metric("Rows in CSV", f"{len(df):,}")
    metrics_cols[1].metric("Feature columns", f"{len(feature_cols)}")
    metrics_cols[2].metric(
        "Active channels",
        f"{len(ELECTRODE_NAMES) - len(excluded)} / {len(ELECTRODE_NAMES)}",
    )
    metrics_cols[3].metric("Bands", f"{len(BANDS)}")

    if excluded:
        st.info(f"Excluded channels: **{_format_excluded(excluded)}**")

    _, _, report = filter_features(
        df,
        threshold=threshold,
        feature_cols=feature_cols,
        excluded_channels=excluded,
    )

    st.markdown("**Quality filtering preview**")
    info_cols = st.columns(5)
    info_cols[0].metric("Total rows", report.total_rows)
    info_cols[1].metric("Missing label", report.dropped_missing_label)
    info_cols[2].metric("Missing raw_max_abs", report.dropped_missing_raw_max_abs)
    info_cols[3].metric(
        f"raw_max_abs ≥ {int(threshold)}", report.dropped_above_threshold
    )
    info_cols[4].metric("Missing features", report.dropped_missing_features)
    st.metric("Rows kept", report.rows_remaining)

    if report.class_counts:
        st.markdown("**Class distribution after filtering**")
        dist_df = pd.DataFrame(
            sorted(report.class_counts.items(), key=lambda kv: kv[0]),
            columns=["class", "count"],
        )
        st.bar_chart(dist_df.set_index("class"))
    else:
        st.warning("No rows remain after filtering. Lower the threshold or record more data.")

    for warning in report.warnings:
        st.warning(warning)

    with st.expander("Preview raw CSV (first 50 rows)"):
        st.dataframe(df.head(50), use_container_width=True, hide_index=True)

    return df


def render_model_status_panel(
    *,
    model_path: Path,
    excluded_channels: list[str] | None = None,
) -> dict[str, Any] | None:
    """Compact status panel describing the saved artifact."""

    st.markdown("### Model status")
    artifact = _safe_load_artifact(model_path, warn=True)
    if artifact is None:
        return None

    artifact_excluded = list(artifact.get("excluded_channels") or [])

    cols = st.columns(4)
    cols[0].metric("Artifact", model_path.name)
    cols[1].metric("Classes", len(artifact.get("class_names", [])))
    cols[2].metric("Features", len(artifact.get("feature_cols", [])))
    cols[3].metric(
        "raw_max_abs threshold",
        int(artifact.get("raw_max_abs_threshold", DEFAULT_ARTIFACT_THRESHOLD)),
    )

    created_utc = artifact.get("created_utc", "unknown")
    metrics = artifact.get("metrics", {})
    st.caption(f"Created (UTC): {created_utc}")
    if "accuracy" in metrics:
        st.caption(f"Last training accuracy: {metrics['accuracy']:.1%}")
    st.caption(f"Excluded channels (saved in artifact): **{_format_excluded(artifact_excluded)}**")

    if excluded_channels is not None and sorted(excluded_channels) != sorted(artifact_excluded):
        st.warning(
            "**Channel exclusion changed.** The sidebar selection "
            f"({_format_excluded(excluded_channels)}) does not match what "
            f"the model was trained with ({_format_excluded(artifact_excluded)}). "
            "Retrain the model before running a live session, or the "
            "feature columns will not line up."
        )

    with st.expander("Show class names & feature columns"):
        st.write("Classes:", artifact.get("class_names", []))
        st.write("Feature columns:", artifact.get("feature_cols", []))
        st.write("Excluded channels:", artifact_excluded or [])

    return artifact


# ---------------------------------------------------------------------------
# Section B — train XGBoost
# ---------------------------------------------------------------------------


def render_model_training_panel(
    *,
    df: pd.DataFrame | None,
    threshold: float,
    model_path: Path,
    excluded_channels: list[str] | None = None,
    key_prefix: str = "rtfocus",
) -> None:
    """Train/retrain button + metrics, confusion matrix, importances."""

    st.markdown("### Train / retrain XGBoost")
    st.caption(
        "Trains a multi-class XGBoost focus classifier and writes the "
        "artifact to the configured path."
    )

    excluded = list(excluded_channels or [])
    if excluded:
        st.info(
            f"This run will exclude: **{_format_excluded(excluded)}** "
            "(their bandpower features will not be part of the model)."
        )

    train_clicked = st.button(
        "Train / Retrain XGBoost",
        type="primary",
        use_container_width=True,
        disabled=df is None,
        key=f"{key_prefix}_train_btn",
    )

    if train_clicked and df is not None:
        with st.spinner("Training XGBoost on bandpower features…"):
            try:
                result = train_focus_model(
                    df, threshold=threshold, excluded_channels=excluded
                )
                save_artifact(result, model_path=model_path)
                st.session_state["last_training_result"] = result
                st.success(f"Model saved to {model_path}.")
            except Exception as exc:
                st.error(f"Training failed: {type(exc).__name__}: {exc}")

    result = st.session_state.get("last_training_result")
    if result is None:
        return

    metrics = result.metrics
    st.markdown("**Summary**")
    summary_cols = st.columns(4)
    summary_cols[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    summary_cols[1].metric("Train rows", metrics["n_train"])
    summary_cols[2].metric("Test rows", metrics["n_test"])
    summary_cols[3].metric("Classes", len(result.class_names))

    if metrics.get("evaluated_on_training_data"):
        st.info(
            "Dataset was too small for a held-out split. Metrics were "
            "computed on the training rows themselves."
        )

    report_dict = metrics["classification_report"]
    report_rows = []
    for cls in result.class_names:
        row = report_dict.get(cls, {})
        report_rows.append({
            "class": cls,
            "precision": row.get("precision", 0.0),
            "recall": row.get("recall", 0.0),
            "f1": row.get("f1-score", 0.0),
            "support": int(row.get("support", 0)),
        })
    st.markdown("**Classification report**")
    st.dataframe(
        pd.DataFrame(report_rows).style.format({
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    cm_col, imp_col = st.columns(2, gap="large")
    with cm_col:
        st.markdown("**Confusion matrix**")
        fig = _confusion_matrix_figure(
            metrics["confusion_matrix"],
            metrics["confusion_matrix_labels"],
        )
        st.pyplot(fig, clear_figure=True)
    with imp_col:
        st.markdown("**Top 20 feature importances (gain)**")
        top_imp = pd.DataFrame(result.importances[:20], columns=["feature", "gain"])
        st.bar_chart(top_imp.set_index("feature"))

    rep = result.filter_report
    with st.expander("Filter report from this training run"):
        st.json(rep.to_dict())


# ---------------------------------------------------------------------------
# Section C — real-time 1-minute prediction
# ---------------------------------------------------------------------------


def render_live_prediction_panel(
    *,
    artifact: dict[str, Any] | None,
    model_path: Path,
    serial_port: str,
    window_seconds: int,
    minutes: float,
    num_channels: int,
    artifact_threshold: float,
    excluded_channels: list[str] | None = None,
    key_prefix: str = "rtfocus",
) -> None:
    """Live recording + per-window UI + final session report."""

    st.markdown("### Real-time 1-minute prediction")
    st.caption(
        "Records live EEG from the Knight Board, splits it into "
        f"{window_seconds}-second windows, and predicts focus with the "
        "trained XGBoost model."
    )

    sidebar_excluded = list(excluded_channels or [])
    artifact_excluded: list[str] = []
    if artifact is not None:
        artifact_excluded = list(artifact.get("excluded_channels") or [])
        active_channels = [
            e for e in ELECTRODE_NAMES[: int(num_channels)]
            if e not in set(artifact_excluded)
        ]
        st.caption(
            f"Live session will use **{len(active_channels)} of {int(num_channels)}** "
            "EEG channels. "
            f"Excluded (from artifact): **{_format_excluded(artifact_excluded)}**."
        )
        if sorted(sidebar_excluded) != sorted(artifact_excluded):
            st.warning(
                "**Channel exclusion mismatch.** The sidebar selection "
                f"({_format_excluded(sidebar_excluded)}) does not match what "
                f"the model was trained with ({_format_excluded(artifact_excluded)}). "
                "The live session will use the model's saved exclusion. "
                "Retrain the model to apply the new sidebar selection."
            )

    total_seconds = int(round(float(minutes) * 60))
    total_windows = max(1, total_seconds // int(window_seconds))
    st.write(
        f"Plan: {minutes:g} minute(s) → {total_windows} window(s) of "
        f"{window_seconds} s each."
    )

    start_clicked = st.button(
        "Start Real-Time Analysis",
        type="primary",
        use_container_width=True,
        disabled=artifact is None,
        key=f"{key_prefix}_start_btn",
    )

    if not start_clicked:
        if "last_session_report" in st.session_state:
            _render_session_report(st.session_state["last_session_report"])
        return

    if artifact is None:
        st.error("No trained model is loaded; train one above first.")
        return

    try:
        from focus_realtime_predictor import (
            LiveFocusPredictor,
            WindowResult,
            summarize_session,
            utc_now,
        )
    except Exception as exc:
        st.error(
            "Failed to import the live predictor. "
            "Is BrainFlow installed? "
            f"({type(exc).__name__}: {exc})"
        )
        return

    progress = st.progress(0.0, text="Connecting to Knight Board…")
    status_box = st.empty()
    metric_row = st.empty()
    rejection_box = st.empty()
    log_box = st.empty()
    log_lines: list[str] = []

    started_utc = utc_now()
    results: list[WindowResult] = []
    accepted_count = 0
    rejected_count = 0
    rejection_reasons: dict[str, int] = {}

    try:
        predictor = LiveFocusPredictor(
            artifact=artifact,
            artifact_path=model_path,
            serial_port=serial_port,
            num_channels=int(num_channels),
            artifact_threshold=float(artifact_threshold),
        )
    except Exception as exc:
        progress.empty()
        st.error(
            "Could not initialize the Knight Board. "
            "Is the serial port correct and the headset connected?\n\n"
            f"{type(exc).__name__}: {exc}"
        )
        return

    try:
        try:
            predictor.start()
        except Exception as exc:
            progress.empty()
            st.error(
                "Could not start streaming from the Knight Board.\n\n"
                f"{type(exc).__name__}: {exc}"
            )
            return

        for i, window_result in enumerate(
            predictor.iter_session(minutes=minutes, window_seconds=window_seconds),
            start=1,
        ):
            window_result.index = i
            window_result.total = total_windows
            results.append(window_result)

            if window_result.accepted:
                accepted_count += 1
            else:
                rejected_count += 1
                rejection_reasons[window_result.reason] = (
                    rejection_reasons.get(window_result.reason, 0) + 1
                )

            progress.progress(
                i / total_windows,
                text=f"Window {i} / {total_windows}",
            )

            with metric_row.container():
                m_cols = st.columns(4)
                m_cols[0].metric("Window", f"{i} / {total_windows}")
                m_cols[1].metric("Accepted", accepted_count)
                m_cols[2].metric("Rejected", rejected_count)
                latest_pred = (
                    _format_class(window_result.predicted_label)
                    if window_result.accepted
                    else "Rejected"
                )
                m_cols[3].metric("Latest", latest_pred)

            with status_box.container():
                if window_result.accepted:
                    probs = window_result.probabilities
                    top = max(probs.items(), key=lambda kv: kv[1])
                    st.markdown(
                        f"**Latest prediction:** "
                        f"<span style='color:{_class_color(window_result.predicted_label)};"
                        f"font-weight:700;font-size:1.1rem;'>"
                        f"{_format_class(window_result.predicted_label)}</span> "
                        f"(top probability {top[1]:.2f})",
                        unsafe_allow_html=True,
                    )
                    prob_df = pd.DataFrame(
                        [{"class": k, "probability": float(v)} for k, v in probs.items()]
                    )
                    st.bar_chart(prob_df.set_index("class"))
                    st.caption(
                        f"raw_max_abs = {window_result.raw_max_abs:.1f} µV "
                        f"(threshold {int(artifact_threshold)})"
                    )
                else:
                    raw_max = (
                        f"{window_result.raw_max_abs:.1f}"
                        if window_result.raw_max_abs is not None
                        else "n/a"
                    )
                    worst_name = window_result.worst_channel_name or "n/a"
                    worst_value = window_result.worst_channel_value
                    if isinstance(worst_value, (int, float)) and np.isfinite(worst_value):
                        worst_value_text = f"{worst_value:.1f}"
                    elif worst_value is None:
                        worst_value_text = "n/a"
                    else:
                        worst_value_text = "non-finite"
                    metric = window_result.worst_channel_metric or "—"
                    st.warning(
                        f"Window {i} rejected — reason: **{window_result.reason}**\n\n"
                        f"Worst channel: **{worst_name}**  "
                        f"({metric} = {worst_value_text})\n\n"
                        f"samples={window_result.samples_collected}, "
                        f"raw_max_abs={raw_max}"
                    )
                    if window_result.per_channel_max_abs:
                        with st.expander(
                            f"Per-channel max abs (window {i})", expanded=False
                        ):
                            channel_rows = [
                                {"channel": ch, "max_abs": float(val)}
                                for ch, val in window_result.per_channel_max_abs.items()
                            ]
                            channel_df = pd.DataFrame(channel_rows).sort_values(
                                "max_abs", ascending=False
                            )
                            st.dataframe(
                                channel_df,
                                use_container_width=True,
                                hide_index=True,
                            )

            if rejection_reasons:
                with rejection_box.container():
                    st.caption("Rejection reasons so far:")
                    st.write(rejection_reasons)

            if window_result.accepted:
                log_lines.append(
                    f"window {i:02d}/{total_windows}: "
                    f"{window_result.predicted_label} "
                    f"(raw_max_abs={window_result.raw_max_abs:.1f})"
                )
            else:
                wname = window_result.worst_channel_name or "n/a"
                wval = window_result.worst_channel_value
                if isinstance(wval, (int, float)) and np.isfinite(wval):
                    wval_text = f"{wval:.1f}"
                else:
                    wval_text = "n/a"
                wmetric = window_result.worst_channel_metric or "—"
                log_lines.append(
                    f"window {i:02d}/{total_windows}: "
                    f"REJECTED ({window_result.reason}) "
                    f"worst={wname} {wmetric}={wval_text}"
                )
            log_box.code("\n".join(log_lines[-12:]) or "(no windows yet)")
    finally:
        try:
            predictor.stop()
        except Exception:
            pass
        progress.empty()

    report = summarize_session(
        results,
        artifact_path=model_path,
        class_names=predictor.class_names,
        artifact_threshold=predictor.artifact_threshold,
        window_seconds=int(window_seconds),
        minutes=float(minutes),
        started_utc=started_utc,
        num_channels=int(num_channels),
    )
    st.session_state["last_session_report"] = report
    _render_session_report(report)


def _render_session_report(report: Any) -> None:
    st.markdown("---")
    st.markdown("### Final 1-minute focus report")

    final_label = report.final_label
    color = _class_color(final_label)
    confidence_text = f"{report.confidence:.1%}" if final_label else "n/a"

    st.markdown(
        f"""
        <div style="
            padding:1.4rem 1.6rem;
            border-radius:18px;
            background:linear-gradient(135deg, rgba(15,23,42,0.85), rgba(15,23,42,0.65));
            border:1px solid rgba(148,163,184,0.18);">
            <div style="font-size:0.85rem;letter-spacing:0.1em;
                color:#94a3b8;text-transform:uppercase;">Final focus state</div>
            <div style="font-size:2.4rem;font-weight:800;color:{color};
                margin-top:0.25rem;">{_format_class(final_label)}</div>
            <div style="color:#cbd5e1;margin-top:0.25rem;">
                Confidence: <strong>{confidence_text}</strong> ·
                Valid windows: <strong>{report.accepted_windows}/{report.total_windows}</strong>
                ({report.valid_ratio:.1%})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    vote_col, prob_col = st.columns(2, gap="large")
    with vote_col:
        st.markdown("**Window vote summary**")
        votes_df = pd.DataFrame(
            [
                {"class": name, "windows": int(report.vote_counts.get(name, 0))}
                for name in report.class_names
            ]
        )
        st.bar_chart(votes_df.set_index("class"))
    with prob_col:
        st.markdown("**Average probabilities**")
        probs_df = pd.DataFrame(
            [
                {
                    "class": name,
                    "probability": float(report.average_probabilities.get(name, 0.0)),
                }
                for name in report.class_names
            ]
        )
        st.bar_chart(probs_df.set_index("class"))

    st.markdown("**Signal quality summary**")
    sig_cols = st.columns(5)
    sig_cols[0].metric("Expected", report.total_windows)
    sig_cols[1].metric("Valid", report.accepted_windows)
    sig_cols[2].metric("Rejected", report.rejected_windows)
    sig_cols[3].metric(
        "Avg raw_max_abs",
        f"{report.raw_max_abs_mean:.0f}" if report.raw_max_abs_mean is not None else "n/a",
    )
    sig_cols[4].metric(
        "Max raw_max_abs",
        f"{report.raw_max_abs_max:.0f}" if report.raw_max_abs_max is not None else "n/a",
    )
    if report.rejection_reasons:
        st.write("Rejection reasons:", report.rejection_reasons)

    st.markdown("**Interpretation**")
    if report.valid_ratio < 0.6:
        st.warning(report.interpretation)
    elif final_label == "focus":
        st.success(report.interpretation)
    elif final_label == "medium":
        st.info(report.interpretation)
    else:
        st.error(report.interpretation)

    with st.expander("Technical notes"):
        st.json(dict(report.technical_notes))

    with st.expander("Per-window details"):
        per_window = report.per_window or []
        if per_window:
            window_df = pd.DataFrame(per_window)
            st.dataframe(window_df, use_container_width=True, hide_index=True)
        else:
            st.write("No windows recorded.")

    json_bytes = (
        pd.Series([report.to_dict()]).to_json(orient="records", indent=2).encode("utf-8")
    )
    st.download_button(
        "Download session report (JSON)",
        data=json_bytes,
        file_name=f"focus_session_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
    )


# ---------------------------------------------------------------------------
# Section D — IMU launcher
# ---------------------------------------------------------------------------


def _imu_running(state_key: str) -> bool:
    proc = st.session_state.get(state_key)
    if proc is None:
        return False
    return proc.poll() is None


def render_imu_panel(
    *,
    script_path: Path | None = None,
    state_key: str = "imu_visualizer_process",
    key_prefix: str = "rtfocus",
) -> None:
    """Launch ``imu_head_visualizer.py`` non-blockingly, or warn if missing."""

    target = script_path or DEFAULT_IMU_VISUALIZER_SCRIPT
    st.markdown("### IMU head visualizer (optional)")

    if not target.exists():
        st.warning(
            f"`{target.name}` not found next to the app. "
            "IMU visualization is optional and only available when that "
            "script is present."
        )
        return

    st.caption(
        "Launches the standalone 3D head + IMU visualizer in a new window. "
        "It does not block the dashboard."
    )

    if st.button("Launch IMU Visualizer", key=f"{key_prefix}_launch_imu_btn"):
        if _imu_running(state_key):
            st.info("IMU visualizer is already running.")
        else:
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(target)],
                    cwd=str(target.parent),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                )
                st.session_state[state_key] = proc
                st.success(f"IMU visualizer launched (PID {proc.pid}).")
            except Exception as exc:
                st.error(
                    f"Failed to launch IMU visualizer: {type(exc).__name__}: {exc}"
                )

    if _imu_running(state_key):
        proc = st.session_state[state_key]
        st.info(f"IMU visualizer is currently running (PID {proc.pid}).")


# ---------------------------------------------------------------------------
# Page composition
# ---------------------------------------------------------------------------


def render_realtime_focus_page(
    *,
    csv_path: Path | None = None,
    model_path: Path | None = None,
    default_threshold: float = DEFAULT_ARTIFACT_THRESHOLD,
    default_serial_port: str = DEFAULT_SERIAL_PORT,
    default_window_seconds: int = 5,
    default_minutes: float = 1.0,
    default_channels: int = 8,
    imu_script_path: Path | None = None,
    imu_state_key: str = "imu_visualizer_process",
    key_prefix: str = "rtfocus",
) -> None:
    """Full real-time focus page (dataset / training / live / IMU)."""

    settings = render_realtime_focus_sidebar(
        csv_path=csv_path,
        model_path=model_path,
        default_threshold=default_threshold,
        default_serial_port=default_serial_port,
        default_window_seconds=default_window_seconds,
        default_minutes=default_minutes,
        default_channels=default_channels,
        key_prefix=key_prefix,
    )

    st.markdown(
        """
        <div class="layout-section">
            <div class="section-title">Real-Time Focus Analysis</div>
            <div class="section-caption">
                Train an XGBoost focus classifier on your recorded windows
                and run a live 1-minute Knight Board session that returns a
                final Focus / Medium / Not Focus decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div style="margin-top: 18px;"></div>', unsafe_allow_html=True)

    df = _safe_load_dataframe(settings["csv_path"])

    tab_dataset, tab_train, tab_live, tab_imu = st.tabs(
        ["Dataset & Model Status", "Train XGBoost", "Real-Time 1-Minute Prediction", "IMU Visualizer"]
    )

    with tab_dataset:
        if df is not None:
            render_dataset_status_panel(
                threshold=settings["threshold"],
                csv_path=settings["csv_path"],
                excluded_channels=settings["excluded_channels"],
            )
        st.markdown("---")
        render_model_status_panel(
            model_path=settings["model_path"],
            excluded_channels=settings["excluded_channels"],
        )

    with tab_train:
        render_model_training_panel(
            df=df,
            threshold=settings["threshold"],
            model_path=settings["model_path"],
            excluded_channels=settings["excluded_channels"],
            key_prefix=key_prefix,
        )

    with tab_live:
        artifact = _safe_load_artifact(settings["model_path"], warn=True)
        render_live_prediction_panel(
            artifact=artifact,
            model_path=settings["model_path"],
            serial_port=settings["serial_port"],
            window_seconds=settings["window_seconds"],
            minutes=settings["minutes"],
            num_channels=settings["num_channels"],
            artifact_threshold=settings["threshold"],
            excluded_channels=settings["excluded_channels"],
            key_prefix=key_prefix,
        )

    with tab_imu:
        render_imu_panel(
            script_path=imu_script_path,
            state_key=imu_state_key,
            key_prefix=key_prefix,
        )
