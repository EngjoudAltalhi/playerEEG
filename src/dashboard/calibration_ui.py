"""Reusable Streamlit components for the per-subject calibration workflow.

This module is the single source of truth for the calibration UI.
Both ``app.py`` (the main dashboard, supported launcher) and the
backup ``calibration_dashboard.py`` import :func:`render_calibration_page`
so the UI is defined once and behaves identically in both places.

All profile creation, persistence, and prediction logic lives in
:mod:`calibration_utils`; this module only renders Streamlit
components. Live EEG capture is delegated to
:class:`focus_realtime_predictor.LiveFocusPredictor` so no signal
processing or hardware logic is duplicated here.

The page never calls ``st.set_page_config`` or ``st.title`` itself;
the caller controls the chrome. Widget keys and session-state keys
are prefixed with ``key_prefix`` (default ``"cal"``) to avoid
collisions when the calibration page is embedded inside another
multi-mode dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.calibration.calibration_utils import (
    CALIBRATION_LABELS,
    CalibrationProfile,
    CalibrationSample,
    DEFAULT_BACKUP_DIR,
    DEFAULT_PROFILE_DIR,
    build_calibration_profile,
    class_warnings,
    find_profile_path,
    load_profile,
    predict_with_profile,
    save_profile,
    validate_profile_against_artifact,
)
from src.training.focus_xgboost_trainer import (
    DEFAULT_ARTIFACT_THRESHOLD,
    ELECTRODE_NAMES,
    load_artifact,
)


DEFAULT_MODEL_PATH = Path(
    "training_recordings/focus_xgb_3class_subject_general.joblib"
)
DEFAULT_SERIAL_PORT = "/dev/cu.usbmodemFX2348N1"
DEFAULT_WINDOW_SECONDS = 10
DEFAULT_WINDOWS_PER_LABEL = 6
DEFAULT_CHANNELS = 8
DEFAULT_LIVE_TEST_WINDOWS = 12
DEFAULT_SUBJECT_ID = "subject_03"

CLASS_COLORS = {
    "focus": "#22c55e",
    "medium": "#facc15",
    "not_focus": "#ef4444",
}

CLASS_DISPLAY = {
    "focus": "Focus",
    "medium": "Medium",
    "not_focus": "Not Focus",
}

# Confidence gates for combining the calibrated nearest-centroid output
# with the trained model's softmax output. These are deliberately
# conservative defaults: the calibrated head only overrides the model
# when its top probability is clearly above 0.55 AND its top-vs-second
# margin is at least 0.10. Otherwise a highly confident model wins.
CALIBRATED_CONFIDENCE_THRESHOLD = 0.55
CALIBRATED_MARGIN_THRESHOLD = 0.10
MODEL_CONFIDENCE_THRESHOLD = 0.70


# ---------------------------------------------------------------------------
# Display formatting helpers (UI-only, no math / no model changes)
# ---------------------------------------------------------------------------


def _format_label(label: Any) -> str:
    """Return a friendly label (e.g. ``focus`` -> ``Focus``)."""

    if label is None:
        return "—"
    if not isinstance(label, str) or not label.strip():
        return "—"
    return CLASS_DISPLAY.get(label, label.replace("_", " ").title())


def _format_signal(raw_max_abs: Any) -> str:
    """Render ``raw_max_abs`` as ``25.1k`` / ``123.4`` / ``n/a``."""

    if raw_max_abs is None:
        return "n/a"
    try:
        val = float(raw_max_abs)
    except (TypeError, ValueError):
        return "n/a"
    if val != val:  # NaN
        return "n/a"
    if abs(val) >= 1_000:
        return f"{val / 1000:.1f}k"
    return f"{val:.1f}"


def _format_pct(p: Any) -> str:
    """Render a probability in ``0..1`` as a percentage string (``82.0%``)."""

    if p is None:
        return "—"
    try:
        return f"{float(p) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _decide_window(
    *,
    model_label: str | None,
    model_top_p: float | None,
    calibrated_label: str | None,
    calibrated_top_p: float | None,
    calibrated_margin: float | None,
) -> tuple[str | None, str, float, bool]:
    """Combine model + calibrated outputs into one final per-window decision.

    Rule (per the May 2026 confidence-gate change):

    1. If ``calibrated_top_p >= CALIBRATED_CONFIDENCE_THRESHOLD`` **and**
       ``calibrated_margin >= CALIBRATED_MARGIN_THRESHOLD`` → use the
       calibrated label (calibration is clearly confident).
    2. Else if ``model_top_p >= MODEL_CONFIDENCE_THRESHOLD`` → fall back
       to the model label (model is highly confident).
    3. Else → keep the calibrated label, but mark the decision as
       *Low Confidence* so the UI can flag it.

    Returns ``(final_label, source, final_confidence, low_flag)``.
    ``source`` is one of ``"calibrated"``, ``"model"`` or
    ``"calibrated_low"``. This helper does **not** touch any calibration
    math, model inference, or hardware logic — it only decides which of
    two already-computed outputs to display as the per-window result.
    """

    cal_p = float(calibrated_top_p) if calibrated_top_p is not None else 0.0
    cal_m = float(calibrated_margin) if calibrated_margin is not None else 0.0
    mod_p = float(model_top_p) if model_top_p is not None else 0.0

    if (
        calibrated_label is not None
        and cal_p >= CALIBRATED_CONFIDENCE_THRESHOLD
        and cal_m >= CALIBRATED_MARGIN_THRESHOLD
    ):
        return calibrated_label, "calibrated", cal_p, False

    if model_label is not None and mod_p >= MODEL_CONFIDENCE_THRESHOLD:
        return model_label, "model", mod_p, False

    # Fall through: calibration is uncertain, model is also not very
    # confident -> keep calibration but flag it as low-confidence.
    return calibrated_label, "calibrated_low", cal_p, True


def _build_simple_row(
    *,
    window_num: int,
    raw_max_abs: Any,
    model_pred: Any,
    calibrated_pred: Any,
    final_pred: Any = None,
    final_confidence: float | None = None,
    final_is_low: bool = False,
    status: str,
) -> dict[str, Any]:
    """Assemble one row of the user-facing per-window summary table."""

    confidence_text = _format_pct(final_confidence)
    if final_is_low and confidence_text != "—":
        confidence_text = f"{confidence_text} (Low)"

    return {
        "Window": int(window_num),
        "Signal": _format_signal(raw_max_abs),
        "Model": _format_label(model_pred),
        "Calibrated": _format_label(calibrated_pred),
        "Final": _format_label(final_pred),
        "Confidence": confidence_text,
        "Status": status,
    }


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------


def _ss_key(prefix: str, name: str) -> str:
    return f"{prefix}_{name}"


def _init_session_state(prefix: str) -> None:
    samples_key = _ss_key(prefix, "calib_samples")
    if samples_key not in st.session_state:
        st.session_state[samples_key] = {label: [] for label in CALIBRATION_LABELS}

    rejected_key = _ss_key(prefix, "calib_rejected")
    if rejected_key not in st.session_state:
        st.session_state[rejected_key] = []

    summary_key = _ss_key(prefix, "live_test_summary")
    if summary_key not in st.session_state:
        st.session_state[summary_key] = None


def _reset_calibration_state(prefix: str) -> None:
    st.session_state[_ss_key(prefix, "calib_samples")] = {
        label: [] for label in CALIBRATION_LABELS
    }
    st.session_state[_ss_key(prefix, "calib_rejected")] = []


# ---------------------------------------------------------------------------
# Artifact + feature helpers
# ---------------------------------------------------------------------------


def _safe_load_artifact(model_path: Path) -> dict[str, Any] | None:
    if not model_path.exists():
        st.error(
            f"Model artifact not found at `{model_path}`. "
            "Train a model first or fix the path in the sidebar."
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


def _features_aligned_to_model(
    features: dict[str, float],
    feature_cols: list[str],
) -> dict[str, float]:
    missing = [c for c in feature_cols if c not in features]
    if missing:
        raise RuntimeError(
            "Live feature dict is missing model feature columns: "
            + ", ".join(missing[:8])
            + ("…" if len(missing) > 8 else "")
        )
    return {c: float(features[c]) for c in feature_cols}


# ---------------------------------------------------------------------------
# Calibration recording
# ---------------------------------------------------------------------------


def _record_calibration_class(
    *,
    prefix: str,
    label: str,
    model_path: Path,
    serial_port: str,
    num_channels: int,
    window_seconds: int,
    target_windows: int,
    artifact: dict[str, Any],
    feature_cols: list[str],
) -> None:
    """Block while recording ``target_windows`` accepted windows for ``label``."""

    try:
        from src.realtime.focus_realtime_predictor import LiveFocusPredictor
    except Exception as exc:
        st.error(
            f"Failed to import the live predictor: {type(exc).__name__}: {exc}. "
            "Is BrainFlow installed?"
        )
        return

    max_attempts = max(target_windows, target_windows * 3)
    progress = st.progress(0.0, text=f"Recording {label} (0/{target_windows})…")
    status_box = st.empty()
    log_box = st.empty()
    log_lines: list[str] = []

    accepted = 0
    attempts = 0

    try:
        predictor = LiveFocusPredictor(
            artifact=artifact,
            artifact_path=model_path,
            serial_port=serial_port,
            num_channels=int(num_channels),
        )
    except Exception as exc:
        progress.empty()
        st.error(
            "Could not initialize the Knight Board. Check the serial port "
            f"and headset connection.\n\n{type(exc).__name__}: {exc}"
        )
        return

    samples_key = _ss_key(prefix, "calib_samples")
    rejected_key = _ss_key(prefix, "calib_rejected")

    try:
        try:
            predictor.start()
        except Exception as exc:
            progress.empty()
            st.error(
                "Could not start the Knight Board stream.\n\n"
                f"{type(exc).__name__}: {exc}"
            )
            return

        while accepted < int(target_windows) and attempts < max_attempts:
            attempts += 1
            try:
                result = predictor.collect_window(int(window_seconds))
            except Exception as exc:
                st.error(
                    "Window collection crashed; aborting this calibration run.\n\n"
                    f"{type(exc).__name__}: {exc}"
                )
                break

            if result.accepted:
                accepted += 1
                try:
                    aligned = _features_aligned_to_model(
                        result.features, feature_cols
                    )
                except Exception as exc:
                    st.error(str(exc))
                    break

                sample = CalibrationSample(
                    label=label,
                    features=aligned,
                    raw_max_abs=result.raw_max_abs,
                    timestamp_utc=result.timestamp_utc,
                    model_prediction=result.predicted_label,
                    model_probabilities=(
                        dict(result.probabilities) if result.probabilities else None
                    ),
                    reason=result.reason,
                )
                st.session_state[samples_key][label].append(sample)

                progress.progress(
                    accepted / int(target_windows),
                    text=f"Recording {label} ({accepted}/{target_windows})",
                )
                top_prob = (
                    max(result.probabilities.values())
                    if result.probabilities
                    else 0.0
                )
                with status_box.container():
                    cols = st.columns(4)
                    cols[0].metric("Accepted", f"{accepted}/{target_windows}")
                    cols[1].metric("Attempts", attempts)
                    cols[2].metric(
                        "raw_max_abs",
                        f"{result.raw_max_abs:.0f}"
                        if result.raw_max_abs is not None
                        else "n/a",
                    )
                    cols[3].metric(
                        "Model (informational)",
                        f"{result.predicted_label} ({top_prob:.2f})"
                        if result.predicted_label
                        else "—",
                    )
                log_lines.append(
                    f"window {attempts:02d}: ACCEPTED "
                    f"raw_max_abs={result.raw_max_abs:.1f} "
                    f"model={result.predicted_label}"
                )
            else:
                st.session_state[rejected_key].append({
                    "label": label,
                    "reason": result.reason,
                    "raw_max_abs": result.raw_max_abs,
                    "worst_channel_name": result.worst_channel_name,
                    "worst_channel_value": result.worst_channel_value,
                    "worst_channel_metric": result.worst_channel_metric,
                    "samples_collected": result.samples_collected,
                    "timestamp_utc": result.timestamp_utc,
                })
                worst_text = (
                    f"{result.worst_channel_name}="
                    f"{result.worst_channel_value:.1f}"
                    if (
                        result.worst_channel_name
                        and isinstance(result.worst_channel_value, (int, float))
                        and np.isfinite(result.worst_channel_value)
                    )
                    else "n/a"
                )
                with status_box.container():
                    st.warning(
                        f"Rejected window — reason: **{result.reason}**  "
                        f"worst channel: **{worst_text}**"
                    )
                log_lines.append(
                    f"window {attempts:02d}: REJECTED ({result.reason}) "
                    f"worst={worst_text}"
                )

            log_box.code("\n".join(log_lines[-12:]) or "(no windows yet)")
    finally:
        try:
            predictor.stop()
        except Exception:
            pass
        progress.empty()

    if accepted < int(target_windows):
        st.warning(
            f"Stopped after {attempts} attempts with {accepted}/{target_windows} "
            "accepted windows. You can press the button again to add more."
        )
    else:
        st.success(
            f"Recorded {accepted} accepted **{label}** window(s) "
            f"(after {attempts} attempts)."
        )


# ---------------------------------------------------------------------------
# Calibrated live test
# ---------------------------------------------------------------------------


def _run_calibrated_live_test(
    *,
    prefix: str,
    model_path: Path,
    artifact: dict[str, Any],
    profile: CalibrationProfile,
    serial_port: str,
    num_channels: int,
    window_seconds: int,
    target_windows: int,
) -> None:
    try:
        from src.realtime.focus_realtime_predictor import LiveFocusPredictor
    except Exception as exc:
        st.error(
            f"Failed to import the live predictor: {type(exc).__name__}: {exc}."
        )
        return

    feature_cols = list(artifact["feature_cols"])
    model_class_names = list(artifact["class_names"])

    try:
        validate_profile_against_artifact(
            profile, feature_cols, class_names=model_class_names
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    progress = st.progress(0.0, text=f"Running live test (0/{target_windows})…")
    table_box = st.empty()

    try:
        predictor = LiveFocusPredictor(
            artifact=artifact,
            artifact_path=model_path,
            serial_port=serial_port,
            num_channels=int(num_channels),
        )
    except Exception as exc:
        progress.empty()
        st.error(
            "Could not initialize the Knight Board. Check the serial port.\n\n"
            f"{type(exc).__name__}: {exc}"
        )
        return

    rows: list[dict[str, Any]] = []
    display_rows: list[dict[str, Any]] = []
    calibrated_counts = {label: 0 for label in profile.labels}
    model_counts = {label: 0 for label in model_class_names}
    # Union of labels across calibrated + model class names — the final
    # decision can come from either side, so we seed with both label sets.
    final_counts: dict[str, int] = {label: 0 for label in profile.labels}
    for label in model_class_names:
        final_counts.setdefault(label, 0)
    accepted_count = 0
    rejected_count = 0

    try:
        try:
            predictor.start()
        except Exception as exc:
            progress.empty()
            st.error(
                "Could not start the Knight Board stream.\n\n"
                f"{type(exc).__name__}: {exc}"
            )
            return

        attempts = 0
        max_attempts = max(target_windows, target_windows * 3)
        while accepted_count < int(target_windows) and attempts < max_attempts:
            attempts += 1
            try:
                result = predictor.collect_window(int(window_seconds))
            except Exception as exc:
                st.error(
                    f"Window collection crashed: {type(exc).__name__}: {exc}"
                )
                break

            if result.accepted:
                accepted_count += 1
                try:
                    aligned = _features_aligned_to_model(
                        result.features, feature_cols
                    )
                except Exception as exc:
                    st.error(str(exc))
                    break

                calibrated_label, calibrated_probs, distances = predict_with_profile(
                    aligned, profile
                )
                calibrated_counts[calibrated_label] = (
                    calibrated_counts.get(calibrated_label, 0) + 1
                )
                if result.predicted_label is not None:
                    model_counts[result.predicted_label] = (
                        model_counts.get(result.predicted_label, 0) + 1
                    )

                # ---- per-window confidence-gated final decision ----
                model_top_p_val = (
                    float(max(result.probabilities.values()))
                    if result.probabilities
                    else None
                )
                calibrated_top_p_val = (
                    float(max(calibrated_probs.values())) if calibrated_probs else 0.0
                )
                sorted_cal = sorted(calibrated_probs.values(), reverse=True) if calibrated_probs else []
                calibrated_margin_val = (
                    float(sorted_cal[0] - sorted_cal[1]) if len(sorted_cal) >= 2 else
                    float(sorted_cal[0]) if sorted_cal else 0.0
                )
                final_label, final_source, final_confidence_val, final_is_low = _decide_window(
                    model_label=result.predicted_label,
                    model_top_p=model_top_p_val,
                    calibrated_label=calibrated_label,
                    calibrated_top_p=calibrated_top_p_val,
                    calibrated_margin=calibrated_margin_val,
                )
                if final_label is not None:
                    final_counts[final_label] = final_counts.get(final_label, 0) + 1

                row = {
                    "window": accepted_count,
                    "raw_max_abs": result.raw_max_abs,
                    "model_pred": result.predicted_label,
                    "model_top_p": model_top_p_val,
                    "calibrated_pred": calibrated_label,
                    "calibrated_top_p": calibrated_top_p_val,
                    "calibrated_margin": calibrated_margin_val,
                    "final_pred": final_label,
                    "final_source": final_source,
                    "final_confidence": final_confidence_val,
                    "final_is_low": bool(final_is_low),
                }
                for name in model_class_names:
                    row[f"model_p[{name}]"] = float(
                        (result.probabilities or {}).get(name, 0.0)
                    )
                for name in profile.labels:
                    row[f"calib_p[{name}]"] = float(calibrated_probs.get(name, 0.0))
                    row[f"calib_d[{name}]"] = float(distances.get(name, 0.0))
                rows.append(row)
                display_rows.append(_build_simple_row(
                    window_num=attempts,
                    raw_max_abs=result.raw_max_abs,
                    model_pred=result.predicted_label,
                    calibrated_pred=calibrated_label,
                    final_pred=final_label,
                    final_confidence=final_confidence_val,
                    final_is_low=final_is_low,
                    status="Accepted",
                ))

                progress.progress(
                    accepted_count / int(target_windows),
                    text=f"Running live test ({accepted_count}/{target_windows})",
                )
                with table_box.container():
                    st.dataframe(
                        pd.DataFrame(display_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                    with st.expander("Advanced prediction details", expanded=False):
                        st.dataframe(
                            pd.DataFrame(rows),
                            use_container_width=True,
                            hide_index=True,
                        )
            else:
                rejected_count += 1
                display_rows.append(_build_simple_row(
                    window_num=attempts,
                    raw_max_abs=result.raw_max_abs,
                    model_pred=None,
                    calibrated_pred=None,
                    final_pred=None,
                    final_confidence=None,
                    final_is_low=False,
                    status=f"Rejected ({result.reason})",
                ))
                with table_box.container():
                    st.dataframe(
                        pd.DataFrame(display_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                    with st.expander("Advanced prediction details", expanded=False):
                        if rows:
                            st.dataframe(
                                pd.DataFrame(rows),
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.caption("No accepted windows yet.")
    finally:
        try:
            predictor.stop()
        except Exception:
            pass
        progress.empty()

    final_calibrated = None
    if calibrated_counts and any(calibrated_counts.values()):
        final_calibrated = max(calibrated_counts.items(), key=lambda kv: kv[1])[0]
    final_model = None
    if model_counts and any(model_counts.values()):
        final_model = max(model_counts.items(), key=lambda kv: kv[1])[0]
    final_user = None
    if final_counts and any(final_counts.values()):
        final_user = max(final_counts.items(), key=lambda kv: kv[1])[0]

    # Session-level confidence = mean of the per-window final_confidence
    # values across accepted rows. Math itself is unchanged; this is just
    # an aggregate over numbers _decide_window already returned.
    confidence = 0.0
    if rows:
        vals = [float(r.get("final_confidence", 0.0)) for r in rows]
        if vals:
            confidence = sum(vals) / len(vals)

    summary = {
        "final_calibrated": final_calibrated,
        "final_model": final_model,
        "final_user": final_user,
        "calibrated_counts": calibrated_counts,
        "model_counts": model_counts,
        "final_counts": final_counts,
        "accepted": accepted_count,
        "rejected": rejected_count,
        "rows": rows,
        "display_rows": display_rows,
        "confidence": confidence,
    }
    st.session_state[_ss_key(prefix, "live_test_summary")] = summary
    _render_live_test_summary(summary)


def _render_live_test_summary(summary: dict[str, Any]) -> None:
    if not summary:
        return

    accepted = int(summary.get("accepted", 0) or 0)
    rejected = int(summary.get("rejected", 0) or 0)
    final_calibrated = summary.get("final_calibrated")
    final_model = summary.get("final_model")
    # Stale summaries from before the confidence-gate change won't have
    # final_user / final_counts -> fall back to the calibrated-only fields
    # so old session_state still renders cleanly.
    final_user = summary.get("final_user") or final_calibrated
    final_counts = summary.get("final_counts") or summary.get("calibrated_counts") or {}
    confidence = float(summary.get("confidence", 0.0) or 0.0)
    calibrated_counts = summary.get("calibrated_counts") or {}
    model_counts = summary.get("model_counts") or {}
    display_rows = summary.get("display_rows") or []
    rows_full = summary.get("rows") or []

    if accepted == 0:
        st.error(
            "No valid windows were captured. Please check the headset and try again."
        )
        if display_rows:
            with st.expander("Advanced prediction details", expanded=False):
                st.dataframe(
                    pd.DataFrame(display_rows),
                    use_container_width=True,
                    hide_index=True,
                )
        return

    color = CLASS_COLORS.get(final_user or "", "#94a3b8")
    st.markdown(
        f"""
        <div style="padding:1.4rem 1.6rem;border-radius:18px;
            background:linear-gradient(135deg,rgba(15,23,42,0.85),rgba(15,23,42,0.6));
            border:1px solid rgba(148,163,184,0.18);">
            <div style="font-size:0.8rem;color:#94a3b8;text-transform:uppercase;
                letter-spacing:0.1em;">Final state</div>
            <div style="font-size:2.4rem;font-weight:800;color:{color};
                margin-top:0.25rem;">{_format_label(final_user)}</div>
            <div style="color:#cbd5e1;margin-top:0.25rem;">
                Confidence: <strong>{_format_pct(confidence)}</strong> ·
                Valid windows: <strong>{accepted}</strong> ·
                Rejected: <strong>{rejected}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "When calibration confidence is low, the system falls back to the "
        "model prediction."
    )

    st.markdown("**Final state vote counts**")
    if final_counts:
        vote_cols = st.columns(max(1, len(final_counts)))
        for col, label in zip(vote_cols, final_counts.keys()):
            col.metric(_format_label(label), int(final_counts.get(label, 0)))
        st.bar_chart(
            pd.DataFrame(
                [
                    {"label": _format_label(k), "windows": int(v)}
                    for k, v in final_counts.items()
                ]
            ).set_index("label")
        )

    if display_rows:
        st.markdown("**Per-window summary**")
        st.dataframe(
            pd.DataFrame(display_rows),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Advanced prediction details", expanded=False):
        st.markdown(
            f"Calibrated-only final: **{_format_label(final_calibrated)}**. "
            f"Model-only final: **{_format_label(final_model)}**. "
            "Both are kept here for transparency; the main result above "
            "is driven by the confidence-gated per-window decision."
        )
        if calibrated_counts:
            st.markdown("**Calibrated vote counts (informational)**")
            st.bar_chart(
                pd.DataFrame(
                    [
                        {"label": _format_label(k), "windows": int(v)}
                        for k, v in calibrated_counts.items()
                    ]
                ).set_index("label")
            )
        if model_counts:
            st.markdown("**Model-only vote counts (informational)**")
            st.bar_chart(
                pd.DataFrame(
                    [
                        {"label": _format_label(k), "windows": int(v)}
                        for k, v in model_counts.items()
                    ]
                ).set_index("label")
            )
        if rows_full:
            st.markdown(
                "Full per-window probabilities, margins and calibration distances:"
            )
            st.dataframe(
                pd.DataFrame(rows_full),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No accepted windows yet.")


# ---------------------------------------------------------------------------
# Profile view + save handler
# ---------------------------------------------------------------------------


def _render_profile_view(profile_path: Path) -> CalibrationProfile | None:
    try:
        profile = load_profile(profile_path)
    except Exception as exc:
        st.error(f"Failed to load profile: {type(exc).__name__}: {exc}")
        return None

    st.markdown("### Saved calibration profile")
    cols = st.columns(4)
    cols[0].metric("Subject", profile.subject_id)
    cols[1].metric("Method", profile.method)
    cols[2].metric("Features", len(profile.feature_cols))
    cols[3].metric("Labels", len(profile.labels))
    st.caption(f"Created (UTC): {profile.created_at}")
    if profile.model_artifact_path:
        st.caption(f"Trained against model: `{profile.model_artifact_path}`")

    count_cols = st.columns(len(profile.labels) or 1)
    for col, label in zip(count_cols, profile.labels):
        col.metric(label, profile.counts.get(label, 0))

    warnings = class_warnings(profile.counts)
    for w in warnings:
        st.warning(w)

    with st.expander("Show centroids preview"):
        df_c = pd.DataFrame(profile.centroids, index=profile.feature_cols)
        st.dataframe(df_c.head(15), use_container_width=True)
    with st.expander("Show spreads preview"):
        df_s = pd.DataFrame(profile.spreads, index=profile.feature_cols)
        st.dataframe(df_s.head(15), use_container_width=True)

    st.caption(f"Profile file: `{profile_path}`")
    return profile


def _handle_save_profile(
    *,
    prefix: str,
    subject_id: str,
    artifact: dict[str, Any],
    profile_dir: Path,
    allow_overwrite: bool,
) -> None:
    samples_key = _ss_key(prefix, "calib_samples")
    samples_by_label = st.session_state[samples_key]

    counts = {
        label: len(samples_by_label.get(label, []))
        for label in CALIBRATION_LABELS
    }
    missing = [label for label, n in counts.items() if n == 0]
    if missing:
        st.error(
            "Cannot save profile because the following label(s) have zero "
            "accepted windows: " + ", ".join(missing)
        )
        return

    warnings = class_warnings(counts)
    for w in warnings:
        st.warning(w)

    target_path = profile_dir / f"{subject_id.strip()}_calibration.json"
    if target_path.exists() and not allow_overwrite:
        st.warning(
            f"A profile already exists at `{target_path}`. "
            "Tick **Allow overwrite (with backup)** to replace it. "
            "The previous version will be copied to "
            f"`{DEFAULT_BACKUP_DIR}` automatically."
        )
        return

    try:
        profile = build_calibration_profile(
            subject_id=subject_id,
            samples_by_label=samples_by_label,
            feature_cols=list(artifact["feature_cols"]),
            model_artifact_path=str(artifact.get("model_artifact_path") or ""),
            model_class_names=list(artifact["class_names"]),
        )
    except Exception as exc:
        st.error(f"Could not build profile: {type(exc).__name__}: {exc}")
        return

    try:
        result = save_profile(profile, target_path, overwrite=True)
    except Exception as exc:
        st.error(f"Could not save profile: {type(exc).__name__}: {exc}")
        return

    saved_at = result["path"]
    backup_at = result["backup"]
    st.success(f"Saved calibration profile to `{saved_at}`.")
    if backup_at is not None:
        st.caption(f"Previous profile backed up at `{backup_at}`.")


# ---------------------------------------------------------------------------
# Sidebar + main page
# ---------------------------------------------------------------------------


def _render_sidebar(
    *,
    prefix: str,
    default_subject_id: str,
    default_model_path: Path,
    default_serial_port: str,
    default_channels: int,
    default_window_seconds: int,
    default_windows_per_label: int,
    default_live_test_windows: int,
) -> dict[str, Any]:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-eyebrow">Calibration</div>
                <div class="sidebar-copy">
                    Record a small number of focus / medium / not_focus windows
                    for a new user, then run a calibrated live test.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        subject_id = st.text_input(
            "Subject ID",
            value=default_subject_id,
            key=_ss_key(prefix, "subject_id_input"),
        ).strip()
        model_path_str = st.text_input(
            "Model artifact path",
            value=str(default_model_path),
            key=_ss_key(prefix, "model_path_input"),
        )
        serial_port = st.text_input(
            "Serial port",
            value=default_serial_port,
            key=_ss_key(prefix, "serial_port_input"),
        )
        num_channels = int(
            st.number_input(
                "Channels",
                min_value=1,
                max_value=len(ELECTRODE_NAMES),
                value=int(default_channels),
                step=1,
                key=_ss_key(prefix, "channels_input"),
            )
        )
        window_seconds = int(
            st.number_input(
                "Window seconds",
                min_value=2,
                max_value=60,
                value=int(default_window_seconds),
                step=1,
                key=_ss_key(prefix, "window_seconds_input"),
            )
        )
        windows_per_label = int(
            st.number_input(
                "Calibration windows per label",
                min_value=1,
                max_value=30,
                value=int(default_windows_per_label),
                step=1,
                key=_ss_key(prefix, "windows_per_label_input"),
            )
        )
        live_test_windows = int(
            st.number_input(
                "Live test windows",
                min_value=1,
                max_value=60,
                value=int(default_live_test_windows),
                step=1,
                key=_ss_key(prefix, "live_test_windows_input"),
            )
        )
        allow_overwrite = st.checkbox(
            "Allow overwrite (with backup)",
            value=False,
            key=_ss_key(prefix, "allow_overwrite_input"),
            help=(
                "When a calibration profile already exists for this subject, "
                "the previous file is copied to backup/ before being replaced."
            ),
        )

        st.markdown("---")
        if st.button(
            "Reset in-memory samples",
            type="secondary",
            key=_ss_key(prefix, "reset_btn"),
        ):
            _reset_calibration_state(prefix)
            st.success("In-memory calibration samples cleared.")

    return {
        "subject_id": subject_id,
        "model_path": Path(model_path_str),
        "serial_port": serial_port,
        "num_channels": num_channels,
        "window_seconds": window_seconds,
        "windows_per_label": windows_per_label,
        "live_test_windows": live_test_windows,
        "allow_overwrite": allow_overwrite,
    }


def render_calibration_page(
    *,
    default_subject_id: str = DEFAULT_SUBJECT_ID,
    default_model_path: Path | str = DEFAULT_MODEL_PATH,
    default_serial_port: str = DEFAULT_SERIAL_PORT,
    default_channels: int = DEFAULT_CHANNELS,
    default_window_seconds: int = DEFAULT_WINDOW_SECONDS,
    default_windows_per_label: int = DEFAULT_WINDOWS_PER_LABEL,
    default_live_test_windows: int = DEFAULT_LIVE_TEST_WINDOWS,
    key_prefix: str = "cal",
) -> None:
    """Render the full calibration page (sidebar + main content).

    Suitable for embedding inside the main dashboard. The caller is
    responsible for ``st.set_page_config`` / page-level chrome.
    """

    _init_session_state(key_prefix)

    settings = _render_sidebar(
        prefix=key_prefix,
        default_subject_id=default_subject_id,
        default_model_path=Path(default_model_path),
        default_serial_port=default_serial_port,
        default_channels=default_channels,
        default_window_seconds=default_window_seconds,
        default_windows_per_label=default_windows_per_label,
        default_live_test_windows=default_live_test_windows,
    )

    subject_id = settings["subject_id"]
    model_path = settings["model_path"]

    st.markdown(
        """
        <div class="layout-section">
            <div class="section-title">Personal Calibration &amp; Live Test</div>
            <div class="section-caption">
                Calibrate the headset for this user before starting live focus detection.
            </div>
            <div class="section-caption" style="margin-top: 0.6rem;">
                Complete the three short recording steps below. Keep the headset
                stable and avoid movement during each recording.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div style="margin-top: 18px;"></div>', unsafe_allow_html=True)

    if not subject_id:
        st.warning("Enter a Subject ID in the sidebar before recording.")
        return

    artifact = _safe_load_artifact(model_path)
    if artifact is None:
        return

    # Internals kept for validation + calibration math; not displayed.
    feature_cols = list(artifact["feature_cols"])
    class_names = list(artifact["class_names"])

    # User-facing prompts for what to ask the subject during each recording.
    intro_cols = st.columns(3)
    intro_specs = [
        ("focus", "Focus", "Ask the user to concentrate on a clear task."),
        ("medium", "Medium", "Ask the user to stay relaxed but lightly attentive."),
        ("not_focus", "Not Focus", "Ask the user to relax or casually watch something."),
    ]
    for col, (key, title, prompt) in zip(intro_cols, intro_specs):
        accent = CLASS_COLORS.get(key, "#94a3b8")
        with col:
            st.markdown(
                f"""
                <div class="layout-section" style="min-height: 130px;">
                    <div class="section-title" style="color: {accent};">{title}</div>
                    <div class="section-caption">{prompt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Advanced model details", expanded=False):
        cols = st.columns(4)
        cols[0].metric("Model", model_path.name)
        cols[1].metric("Classes", len(class_names))
        cols[2].metric("Features", len(feature_cols))
        cols[3].metric(
            "raw_max_abs threshold",
            int(artifact.get("raw_max_abs_threshold", DEFAULT_ARTIFACT_THRESHOLD)),
        )
        st.caption(
            f"Class names: {class_names}. Calibration labels: "
            f"{list(CALIBRATION_LABELS)}."
        )

        if any(c not in class_names for c in CALIBRATION_LABELS):
            st.warning(
                "The loaded model does not contain all three calibration "
                f"classes ({CALIBRATION_LABELS}). The calibration profile will "
                "still work, but the model-only comparison will be limited."
            )

    st.markdown("---")
    st.markdown("### Step 1 — Record calibration windows")
    st.caption(
        f"Each click records {settings['windows_per_label']} accepted "
        f"window(s) of {settings['window_seconds']} s on the Knight Board. "
        "Stay in the requested state for the full recording. Rejected "
        "windows do not count."
    )

    samples_by_label = st.session_state[_ss_key(key_prefix, "calib_samples")]
    count_cols = st.columns(3)
    for col, label in zip(count_cols, CALIBRATION_LABELS):
        col.metric(
            f"Accepted {label}",
            len(samples_by_label.get(label, [])),
        )

    button_cols = st.columns(3)
    clicked: dict[str, bool] = {}
    for col, label in zip(button_cols, CALIBRATION_LABELS):
        clicked[label] = col.button(
            f"Record {label}",
            type="primary",
            use_container_width=True,
            key=_ss_key(key_prefix, f"record_{label}_btn"),
        )

    for label, was_clicked in clicked.items():
        if was_clicked:
            _record_calibration_class(
                prefix=key_prefix,
                label=label,
                model_path=model_path,
                serial_port=settings["serial_port"],
                num_channels=settings["num_channels"],
                window_seconds=settings["window_seconds"],
                target_windows=settings["windows_per_label"],
                artifact=artifact,
                feature_cols=feature_cols,
            )

    rejected = st.session_state[_ss_key(key_prefix, "calib_rejected")]
    if rejected:
        with st.expander(
            f"Rejected windows during calibration ({len(rejected)})",
            expanded=False,
        ):
            st.dataframe(
                pd.DataFrame(rejected),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("---")
    st.markdown("### Step 2 — Save calibration profile")
    save_clicked = st.button(
        "Save Calibration Profile",
        type="primary",
        use_container_width=True,
        key=_ss_key(key_prefix, "save_profile_btn"),
    )
    if save_clicked:
        _handle_save_profile(
            prefix=key_prefix,
            subject_id=subject_id,
            artifact=artifact,
            profile_dir=DEFAULT_PROFILE_DIR,
            allow_overwrite=settings["allow_overwrite"],
        )

    profile_path = find_profile_path(subject_id)
    profile: CalibrationProfile | None = None
    st.markdown("---")
    if profile_path.exists():
        profile = _render_profile_view(profile_path)
    else:
        st.info(
            f"No saved profile for `{subject_id}` yet. Record windows above "
            "and click **Save Calibration Profile** to create "
            f"`{profile_path}`."
        )

    st.markdown("---")
    st.markdown("### Step 3 — Run calibrated live test")
    st.caption(
        "Run a 2-minute calibrated live test for a more stable result. "
        "Uses the existing LiveFocusPredictor (no signal processing is "
        "duplicated here) and shows both the model and the calibrated "
        "predictions side-by-side."
    )
    st.caption(
        "Longer tests produce more stable results. "
        "Recommended: 12 windows × 10 seconds."
    )

    if profile is None:
        st.warning(
            "Calibrate and save a profile before running a calibrated live "
            "test. The general model is not biased toward this subject yet."
        )
    else:
        try:
            validate_profile_against_artifact(
                profile, feature_cols, class_names=class_names
            )
            profile_ok = True
        except ValueError as exc:
            st.error(str(exc))
            profile_ok = False

        start_clicked = st.button(
            "Run Calibrated Live Test",
            type="primary",
            use_container_width=True,
            disabled=not profile_ok,
            key=_ss_key(key_prefix, "run_calibrated_test_btn"),
        )
        if start_clicked and profile_ok:
            _run_calibrated_live_test(
                prefix=key_prefix,
                model_path=model_path,
                artifact=artifact,
                profile=profile,
                serial_port=settings["serial_port"],
                num_channels=settings["num_channels"],
                window_seconds=settings["window_seconds"],
                target_windows=settings["live_test_windows"],
            )
        else:
            last_summary = st.session_state.get(
                _ss_key(key_prefix, "live_test_summary")
            )
            if last_summary is not None:
                _render_live_test_summary(last_summary)
