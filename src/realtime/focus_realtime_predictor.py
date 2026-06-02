"""Live EEG focus prediction for the Knight Board.

This module provides everything needed to drive a 1-minute real-time
focus prediction session from the NeuroPawn Knight Board:

* ``LiveFocusPredictor`` — wraps the board, applies the same filtering
  and bandpower extraction as ``eeg_focus_pipeline_fixed.py``, performs
  quality checks, and yields per-window prediction events.
* ``run_focus_session`` — convenience helper that runs a full session
  and returns a structured report.
* CLI entry point for quick terminal testing.

Important design notes
----------------------
* The pipeline mirrors ``eeg_focus_pipeline_fixed.py`` exactly: same
  filters, same electrode order, same Welch PSD, same bandpower bands.
* The artifact threshold (``raw_max_abs``) is taken from the trained
  model so training and inference always agree.
* Feature columns are reordered to exactly match the trained model's
  ``feature_cols`` before prediction. A mismatch raises a clear error.
* ``stop_stream`` / ``release_session`` are always called via try /
  finally so a single bad window can never leave the board in a bad
  state.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd
from brainflow.data_filter import (
    DataFilter,
    DetrendOperations,
    FilterTypes,
    WindowOperations,
)

from src.training.focus_xgboost_trainer import (
    BANDS,
    CLASS_NAMES,
    DEFAULT_ARTIFACT_THRESHOLD,
    DEFAULT_MODEL_PATH,
    ELECTRODE_NAMES,
    load_artifact,
)
from src.hardware.knight_board_init import KnightBoard


DEFAULT_SERIAL_PORT = "/dev/cu.usbmodemFX2348N1"
DEFAULT_WINDOW_SECONDS = 5
DEFAULT_SESSION_MINUTES = 1
DEFAULT_CHANNELS = 8

RAIL_THRESHOLD_UV = 300_000.0
FLAT_STD_THRESHOLD = 1e-6

BAND_RANGES: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class WindowResult:
    """Outcome of processing one 5-second EEG window."""

    index: int
    total: int
    timestamp_utc: str
    accepted: bool
    reason: str
    samples_collected: int
    expected_samples: int
    raw_max_abs: float | None
    predicted_label: str | None = None
    predicted_index: int | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    quality_stats: dict[str, Any] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)
    per_channel_max_abs: dict[str, float] = field(default_factory=dict)
    worst_channel_name: str | None = None
    worst_channel_value: float | None = None
    worst_channel_metric: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "total": self.total,
            "timestamp_utc": self.timestamp_utc,
            "accepted": self.accepted,
            "reason": self.reason,
            "samples_collected": self.samples_collected,
            "expected_samples": self.expected_samples,
            "raw_max_abs": self.raw_max_abs,
            "predicted_label": self.predicted_label,
            "predicted_index": self.predicted_index,
            "probabilities": dict(self.probabilities),
            "quality_stats": dict(self.quality_stats),
            "per_channel_max_abs": dict(self.per_channel_max_abs),
            "worst_channel_name": self.worst_channel_name,
            "worst_channel_value": self.worst_channel_value,
            "worst_channel_metric": self.worst_channel_metric,
        }


@dataclass
class SessionReport:
    """Final report after a 1-minute (or longer) live session."""

    started_utc: str
    finished_utc: str
    duration_seconds: int
    window_seconds: int
    total_windows: int
    accepted_windows: int
    rejected_windows: int
    rejection_reasons: dict[str, int]
    class_names: list[str]
    vote_counts: dict[str, int]
    average_probabilities: dict[str, float]
    final_label: str | None
    confidence: float
    interpretation: str
    valid_ratio: float
    raw_max_abs_mean: float | None
    raw_max_abs_max: float | None
    raw_max_abs_threshold: float
    artifact_path: str
    technical_notes: dict[str, Any]
    per_window: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "duration_seconds": self.duration_seconds,
            "window_seconds": self.window_seconds,
            "total_windows": self.total_windows,
            "accepted_windows": self.accepted_windows,
            "rejected_windows": self.rejected_windows,
            "rejection_reasons": dict(self.rejection_reasons),
            "class_names": list(self.class_names),
            "vote_counts": dict(self.vote_counts),
            "average_probabilities": dict(self.average_probabilities),
            "final_label": self.final_label,
            "confidence": self.confidence,
            "interpretation": self.interpretation,
            "valid_ratio": self.valid_ratio,
            "raw_max_abs_mean": self.raw_max_abs_mean,
            "raw_max_abs_max": self.raw_max_abs_max,
            "raw_max_abs_threshold": self.raw_max_abs_threshold,
            "artifact_path": self.artifact_path,
            "technical_notes": dict(self.technical_notes),
            "per_window": [dict(w) for w in self.per_window],
        }


def filter_window(raw_exg: np.ndarray, fs: int) -> np.ndarray:
    """Apply detrend + bandpass + 2x notch filters to one window."""

    filtered = raw_exg.astype(float).copy()
    for ch in range(filtered.shape[0]):
        DataFilter.detrend(filtered[ch], DetrendOperations.CONSTANT.value)
        DataFilter.perform_bandpass(
            filtered[ch], fs, 3.0, 45.0, 4,
            FilterTypes.BUTTERWORTH_ZERO_PHASE.value, 0,
        )
        DataFilter.perform_bandstop(
            filtered[ch], fs, 49.0, 51.0, 4,
            FilterTypes.BUTTERWORTH_ZERO_PHASE.value, 0,
        )
        DataFilter.perform_bandstop(
            filtered[ch], fs, 59.0, 61.0, 4,
            FilterTypes.BUTTERWORTH_ZERO_PHASE.value, 0,
        )
    return filtered


def extract_features(
    filtered_exg: np.ndarray, fs: int, channel_labels: list[str]
) -> dict[str, float]:
    """Welch PSD bandpower features for each channel and band."""

    features: dict[str, float] = {}
    n_samples = filtered_exg.shape[1]
    nfft = DataFilter.get_nearest_power_of_two(n_samples)

    for ch_idx, label in enumerate(channel_labels):
        signal = filtered_exg[ch_idx].astype(float)
        psd = DataFilter.get_psd_welch(
            signal,
            nfft,
            nfft // 2,
            fs,
            WindowOperations.BLACKMAN_HARRIS.value,
        )
        for band_name, (low, high) in BAND_RANGES.items():
            features[f"{label}_{band_name}"] = float(
                DataFilter.get_band_power(psd, low, high)
            )
    return features


def _per_channel_dict(values: np.ndarray, labels: list[str]) -> dict[str, float]:
    return {
        labels[i]: (float(values[i]) if np.isfinite(values[i]) else float("nan"))
        for i in range(min(len(labels), len(values)))
    }


def quality_check(
    raw_exg: np.ndarray,
    artifact_threshold: float,
    channel_labels: list[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Run signal-quality checks and return ``(accepted, reason, stats)``.

    ``stats`` always includes per-channel diagnostics when raw data is
    available, so callers can tell *which* electrode triggered a
    rejection (e.g. ``worst_channel_name='CP3'``).
    """

    if raw_exg.size == 0:
        return False, "empty_window", {
            "per_channel_max_abs": {},
            "worst_channel_name": None,
            "worst_channel_value": None,
            "worst_channel_metric": None,
        }

    n_channels = int(raw_exg.shape[0])
    if channel_labels is None or len(channel_labels) != n_channels:
        channel_labels = [f"ch{i}" for i in range(n_channels)]

    abs_data = np.abs(raw_exg)
    finite_per_channel = np.isfinite(raw_exg).all(axis=1)
    per_channel_max_abs = np.array(
        [
            float(np.nanmax(abs_data[i])) if finite_per_channel[i] else float("nan")
            for i in range(n_channels)
        ]
    )
    per_channel_std = np.array(
        [
            float(np.nanstd(raw_exg[i])) if finite_per_channel[i] else float("nan")
            for i in range(n_channels)
        ]
    )
    per_channel_max_abs_dict = _per_channel_dict(per_channel_max_abs, channel_labels)
    per_channel_std_dict = _per_channel_dict(per_channel_std, channel_labels)

    base_stats: dict[str, Any] = {
        "per_channel_max_abs": per_channel_max_abs_dict,
        "per_channel_std": per_channel_std_dict,
    }

    if not finite_per_channel.all():
        bad_idx = int(np.argmax(~finite_per_channel))
        bad_name = channel_labels[bad_idx]
        finite_max = (
            float(np.nanmax(per_channel_max_abs[finite_per_channel]))
            if finite_per_channel.any()
            else None
        )
        return False, "non_finite_values", {
            **base_stats,
            "raw_max_abs": finite_max,
            "worst_channel_name": bad_name,
            "worst_channel_value": float("nan"),
            "worst_channel_metric": "non_finite",
        }

    max_abs = float(np.nanmax(per_channel_max_abs))
    std_min = float(np.nanmin(per_channel_std))
    std_max = float(np.nanmax(per_channel_std))
    worst_amp_idx = int(np.nanargmax(per_channel_max_abs))
    worst_amp_name = channel_labels[worst_amp_idx]
    worst_amp_value = float(per_channel_max_abs[worst_amp_idx])
    worst_flat_idx = int(np.nanargmin(per_channel_std))
    worst_flat_name = channel_labels[worst_flat_idx]
    worst_flat_value = float(per_channel_std[worst_flat_idx])

    stats: dict[str, Any] = {
        **base_stats,
        "raw_max_abs": max_abs,
        "raw_min": float(np.nanmin(raw_exg)),
        "raw_max": float(np.nanmax(raw_exg)),
        "raw_mean_abs": float(np.nanmean(abs_data)),
        "raw_std_min": std_min,
        "raw_std_max": std_max,
        "worst_channel_name": worst_amp_name,
        "worst_channel_value": worst_amp_value,
        "worst_channel_metric": "max_abs",
    }

    if max_abs >= RAIL_THRESHOLD_UV:
        return False, "rail_saturation", stats

    if max_abs >= float(artifact_threshold):
        return False, "above_artifact_threshold", stats

    if std_min <= FLAT_STD_THRESHOLD:
        flat_stats = dict(stats)
        flat_stats["worst_channel_name"] = worst_flat_name
        flat_stats["worst_channel_value"] = worst_flat_value
        flat_stats["worst_channel_metric"] = "std"
        return False, "flatline_channel", flat_stats

    return True, "accepted", stats


def _interpretation(final_label: str | None, valid_ratio: float) -> str:
    if valid_ratio < 0.6:
        return "Prediction is unreliable due to poor EEG signal quality."
    if final_label == "focus":
        return "The user appears focused during this session."
    if final_label == "medium":
        return "The user appears moderately focused during this session."
    if final_label == "not_focus":
        return "The user appears not focused during this session."
    return "No prediction available for this session."


class LiveFocusPredictor:
    """Streaming wrapper around the Knight Board + trained XGBoost model."""

    def __init__(
        self,
        artifact: dict[str, Any] | None = None,
        artifact_path: Path | str = DEFAULT_MODEL_PATH,
        serial_port: str = DEFAULT_SERIAL_PORT,
        num_channels: int = DEFAULT_CHANNELS,
        artifact_threshold: float | None = None,
        excluded_channels: list[str] | None = None,
    ) -> None:
        if artifact is None:
            artifact = load_artifact(artifact_path)
        self.artifact = artifact
        self.artifact_path = Path(artifact_path)

        self.model = artifact["model"]
        self.feature_cols: list[str] = list(artifact["feature_cols"])
        self.class_names: list[str] = list(artifact["class_names"])
        self.label_encoder = artifact.get("label_encoder")

        threshold_from_artifact = float(
            artifact.get("raw_max_abs_threshold", DEFAULT_ARTIFACT_THRESHOLD)
        )
        self.artifact_threshold = (
            float(artifact_threshold)
            if artifact_threshold is not None
            else threshold_from_artifact
        )

        self.num_channels = int(num_channels)
        self.full_channel_labels: list[str] = list(
            ELECTRODE_NAMES[: self.num_channels]
        )

        # The artifact is the source of truth. If the artifact predates this
        # feature and has no exclusion list, fall back to whatever the caller
        # passed in. This keeps training and inference in lock-step.
        if "excluded_channels" in artifact:
            artifact_excluded = list(artifact.get("excluded_channels") or [])
        else:
            artifact_excluded = list(excluded_channels or [])
        self.excluded_channels: list[str] = [
            ch for ch in artifact_excluded if ch in self.full_channel_labels
        ]
        self.active_channel_indices: list[int] = [
            i
            for i, label in enumerate(self.full_channel_labels)
            if label not in set(self.excluded_channels)
        ]
        self.active_channel_labels: list[str] = [
            self.full_channel_labels[i] for i in self.active_channel_indices
        ]
        # Keep the legacy alias so older callers still work.
        self.channel_labels: list[str] = list(self.active_channel_labels)

        if not self.active_channel_labels:
            raise RuntimeError(
                "All EEG channels were excluded; nothing left to extract "
                "features from. Re-train without excluding every electrode."
            )

        self.serial_port = serial_port

        self.board: KnightBoard | None = None
        self.sampling_rate: int | None = None

    def _ensure_features_match(self, row_features: dict[str, float]) -> None:
        missing = [c for c in self.feature_cols if c not in row_features]
        if missing:
            raise RuntimeError(
                "Feature columns produced live do not match the trained "
                "model. Missing: "
                + ", ".join(missing[:8])
                + ("…" if len(missing) > 8 else "")
                + ". Re-train with the same electrode layout, or reduce "
                "--channels."
            )

    def start(self) -> None:
        """Open the board and start streaming."""

        if self.board is not None:
            return
        self.board = KnightBoard(self.serial_port, self.num_channels)
        self.board.start_stream()
        self.sampling_rate = int(self.board.sr or self.board.sampling_rate)

    def stop(self) -> None:
        """Stop streaming and release the session, safely."""

        if self.board is None:
            return
        try:
            self.board.stop_stream()
        except Exception:
            pass
        finally:
            self.board = None

    def __enter__(self) -> "LiveFocusPredictor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def collect_window(self, window_seconds: int) -> WindowResult:
        """Collect, filter, extract, and predict for a single window."""

        if self.board is None or self.sampling_rate is None:
            raise RuntimeError("Board not started. Call start() or use 'with'.")

        fs = int(self.sampling_rate)
        expected_samples = int(fs * window_seconds)
        eeg_rows_all = list(self.board.eeg_channels[: self.num_channels])
        eeg_rows_active = [eeg_rows_all[i] for i in self.active_channel_indices]

        # Wait for a real fresh live window before reading.
        # Without this, get_current_board_data() may return nearly the same
        # already-buffered samples across consecutive predictions.
        time.sleep(window_seconds)

        # Read the latest samples without draining the BrainFlow buffer.
        data = None
        deadline = time.time() + 6.0

        while time.time() < deadline:
            data = self.board.board_shim.get_current_board_data(expected_samples)
            if data.shape[1] >= int(expected_samples * 0.90):
                break
            time.sleep(0.2)

        if data is None:
            data = self.board.board_shim.get_current_board_data(expected_samples)

        samples_collected = int(data.shape[1]) if data.size else 0
        print(
            f"LIVE DEBUG | samples_collected={samples_collected} "
            f"expected_samples={expected_samples} "
            f"window_seconds={window_seconds} "
            f"num_channels={self.num_channels} "
            f"active_channels={self.active_channel_labels}"
        )
        timestamp = utc_now()

        if samples_collected < int(expected_samples * 0.90):
            return WindowResult(
                index=0,
                total=0,
                timestamp_utc=timestamp,
                accepted=False,
                reason="not_enough_samples",
                samples_collected=samples_collected,
                expected_samples=expected_samples,
                raw_max_abs=None,
                per_channel_max_abs={},
                worst_channel_name=None,
                worst_channel_value=None,
                worst_channel_metric=None,
            )

        raw_exg = data[eeg_rows_active, :]
        if raw_exg.shape[1] > expected_samples:
            raw_exg = raw_exg[:, -expected_samples:]

        accepted, reason, stats = quality_check(
            raw_exg, self.artifact_threshold, self.active_channel_labels
        )
        if not accepted:
            return WindowResult(
                index=0,
                total=0,
                timestamp_utc=timestamp,
                accepted=False,
                reason=reason,
                samples_collected=samples_collected,
                expected_samples=expected_samples,
                raw_max_abs=stats.get("raw_max_abs"),
                quality_stats=stats,
                per_channel_max_abs=dict(stats.get("per_channel_max_abs", {})),
                worst_channel_name=stats.get("worst_channel_name"),
                worst_channel_value=stats.get("worst_channel_value"),
                worst_channel_metric=stats.get("worst_channel_metric"),
            )

        filtered = filter_window(raw_exg, fs)
        features = extract_features(filtered, fs, self.active_channel_labels)
        self._ensure_features_match(features)

        X = pd.DataFrame([features])[self.feature_cols].astype(float)

        if hasattr(self.model, "predict_proba"):
            proba = np.asarray(self.model.predict_proba(X))[0]
        else:
            preds = self.model.predict(X)
            proba = np.zeros(len(self.class_names))
            try:
                pred_idx = int(preds[0])
            except (TypeError, ValueError):
                pred_idx = int(np.argmax(proba))
            proba[pred_idx] = 1.0

        pred_idx = int(np.argmax(proba))
        pred_label = self.class_names[pred_idx]

        # Focus calibration rule:
        # The 3-class model may classify high-focus windows as "medium"
        # when the focus probability is close to the medium probability.
        # In live display, treat near-boundary medium/focus cases as focus.
        if "focus" in self.class_names and "medium" in self.class_names:
            focus_idx = self.class_names.index("focus")
            medium_idx = self.class_names.index("medium")

            focus_prob = float(proba[focus_idx])
            medium_prob = float(proba[medium_idx])

            if (
                pred_label == "medium"
                and focus_prob >= 0.35
                and (medium_prob - focus_prob) <= 0.20
            ):
                pred_idx = focus_idx
                pred_label = "focus"

        probabilities = {
            self.class_names[i]: float(proba[i]) for i in range(len(self.class_names))
        }

        print(
            "LIVE PROBA | "
            + " ".join(
                f"{name}={probabilities[name]:.3f}"
                for name in self.class_names
            )
            + f" | final={pred_label}"
        )

        return WindowResult(
            index=0,
            total=0,
            timestamp_utc=timestamp,
            accepted=True,
            reason="accepted",
            samples_collected=samples_collected,
            expected_samples=expected_samples,
            raw_max_abs=stats.get("raw_max_abs"),
            predicted_label=pred_label,
            predicted_index=pred_idx,
            probabilities=probabilities,
            quality_stats=stats,
            features=features,
            per_channel_max_abs=dict(stats.get("per_channel_max_abs", {})),
            worst_channel_name=stats.get("worst_channel_name"),
            worst_channel_value=stats.get("worst_channel_value"),
            worst_channel_metric=stats.get("worst_channel_metric"),
        )

    def iter_session(
        self,
        minutes: float = DEFAULT_SESSION_MINUTES,
        window_seconds: int = DEFAULT_WINDOW_SECONDS,
    ) -> Iterator[WindowResult]:
        """Yield one ``WindowResult`` per window for the given duration."""

        total_seconds = int(round(float(minutes) * 60))
        total_windows = max(1, total_seconds // int(window_seconds))
        for i in range(total_windows):
            result = self.collect_window(window_seconds)
            result.index = i + 1
            result.total = total_windows
            yield result


def summarize_session(
    results: list[WindowResult],
    *,
    artifact_path: Path | str,
    class_names: list[str],
    artifact_threshold: float,
    window_seconds: int,
    minutes: float,
    started_utc: str,
    num_channels: int,
) -> SessionReport:
    """Aggregate per-window results into a final session report."""

    total_seconds = int(round(float(minutes) * 60))
    total_windows = max(1, total_seconds // int(window_seconds))

    accepted_results = [r for r in results if r.accepted]
    rejected_results = [r for r in results if not r.accepted]

    rejection_reasons: dict[str, int] = {}
    for r in rejected_results:
        rejection_reasons[r.reason] = rejection_reasons.get(r.reason, 0) + 1

    vote_counts = {name: 0 for name in class_names}
    avg_probs = {name: 0.0 for name in class_names}
    raw_max_values: list[float] = []

    for r in accepted_results:
        if r.predicted_label in vote_counts:
            vote_counts[r.predicted_label] += 1
        for name in class_names:
            avg_probs[name] += float(r.probabilities.get(name, 0.0))
        if r.raw_max_abs is not None:
            raw_max_values.append(float(r.raw_max_abs))

    if accepted_results:
        for name in class_names:
            avg_probs[name] /= len(accepted_results)
        final_label = max(class_names, key=lambda n: avg_probs[n])
        confidence = float(avg_probs[final_label])
    else:
        final_label = None
        confidence = 0.0

    valid_ratio = (
        len(accepted_results) / total_windows if total_windows > 0 else 0.0
    )

    raw_max_mean = float(np.mean(raw_max_values)) if raw_max_values else None
    raw_max_max = float(np.max(raw_max_values)) if raw_max_values else None

    interpretation = _interpretation(final_label, valid_ratio)

    return SessionReport(
        started_utc=started_utc,
        finished_utc=utc_now(),
        duration_seconds=total_seconds,
        window_seconds=int(window_seconds),
        total_windows=int(total_windows),
        accepted_windows=len(accepted_results),
        rejected_windows=len(rejected_results),
        rejection_reasons=rejection_reasons,
        class_names=list(class_names),
        vote_counts=vote_counts,
        average_probabilities=avg_probs,
        final_label=final_label,
        confidence=confidence,
        interpretation=interpretation,
        valid_ratio=valid_ratio,
        raw_max_abs_mean=raw_max_mean,
        raw_max_abs_max=raw_max_max,
        raw_max_abs_threshold=float(artifact_threshold),
        artifact_path=str(artifact_path),
        technical_notes={
            "model_used": "XGBoost",
            "window_size_seconds": int(window_seconds),
            "session_duration_seconds": total_seconds,
            "features": "EEG bandpower features (delta, theta, alpha, beta, gamma)",
            "channels_used": int(num_channels),
            "filtering": "detrend + 3-45 Hz bandpass + 49-51 Hz and 59-61 Hz notch",
            "psd": "Welch PSD with Blackman-Harris window",
        },
        per_window=[r.to_dict() for r in results],
    )


def run_focus_session(
    *,
    minutes: float = DEFAULT_SESSION_MINUTES,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    num_channels: int = DEFAULT_CHANNELS,
    serial_port: str = DEFAULT_SERIAL_PORT,
    artifact_path: Path | str = DEFAULT_MODEL_PATH,
    artifact_threshold: float | None = None,
    excluded_channels: list[str] | None = None,
    on_window: Callable[[WindowResult], None] | None = None,
) -> SessionReport:
    """Run a full live focus prediction session and return the report.

    Use ``on_window`` to receive a callback after every window if you
    want to drive a progress UI (Streamlit, terminal, etc.).
    """

    started_utc = utc_now()
    artifact = load_artifact(artifact_path)
    predictor = LiveFocusPredictor(
        artifact=artifact,
        artifact_path=artifact_path,
        serial_port=serial_port,
        num_channels=num_channels,
        artifact_threshold=artifact_threshold,
        excluded_channels=excluded_channels,
    )

    results: list[WindowResult] = []
    try:
        predictor.start()
        for window_result in predictor.iter_session(
            minutes=minutes, window_seconds=window_seconds
        ):
            results.append(window_result)
            if on_window is not None:
                try:
                    on_window(window_result)
                except Exception as exc:
                    print(f"[on_window callback error] {type(exc).__name__}: {exc}")
    finally:
        predictor.stop()

    return summarize_session(
        results,
        artifact_path=artifact_path,
        class_names=predictor.class_names,
        artifact_threshold=predictor.artifact_threshold,
        window_seconds=window_seconds,
        minutes=minutes,
        started_utc=started_utc,
        num_channels=num_channels,
    )


def _print_session_report(report: SessionReport) -> None:
    print("\n=== Final 1-Minute Focus Report ===")
    final = report.final_label if report.final_label is not None else "n/a"
    print(f"Final Focus State : {final}")
    print(f"Confidence        : {report.confidence:.3f}")
    print(f"Valid windows     : {report.accepted_windows} / {report.total_windows}")
    print(f"Valid ratio       : {report.valid_ratio:.1%}")

    print("\nWindow vote summary:")
    for name in report.class_names:
        print(f"  {name:<12s} {report.vote_counts.get(name, 0)}")

    print("\nAverage probabilities:")
    for name in report.class_names:
        print(f"  {name:<12s} {report.average_probabilities.get(name, 0.0):.3f}")

    print("\nSignal quality summary:")
    print(f"  total windows expected : {report.total_windows}")
    print(f"  valid windows          : {report.accepted_windows}")
    print(f"  rejected windows       : {report.rejected_windows}")
    print(f"  average raw_max_abs    : {report.raw_max_abs_mean}")
    print(f"  max raw_max_abs        : {report.raw_max_abs_max}")
    print(f"  threshold used         : {report.raw_max_abs_threshold}")
    print(f"  rejection reasons      : {report.rejection_reasons}")

    print(f"\nInterpretation: {report.interpretation}")

    print("\nTechnical notes:")
    for key, value in report.technical_notes.items():
        print(f"  {key:<28s} {value}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a live 1-minute focus prediction session on the Knight Board."
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=DEFAULT_SESSION_MINUTES,
        help="Session duration in minutes (default: 1).",
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=DEFAULT_WINDOW_SECONDS,
        help="Window length in seconds (default: 5).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=DEFAULT_CHANNELS,
        help="Number of EEG channels (default: 8).",
    )
    parser.add_argument(
        "--serial-port",
        default=DEFAULT_SERIAL_PORT,
        help=f"Knight Board serial port (default: {DEFAULT_SERIAL_PORT}).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained XGBoost artifact.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override raw_max_abs artifact threshold (default: value saved in artifact).",
    )
    args = parser.parse_args()

    def _terminal_callback(result: WindowResult) -> None:
        if result.accepted:
            top = max(result.probabilities.items(), key=lambda kv: kv[1])
            print(
                f"[window {result.index}/{result.total}] "
                f"ACCEPTED  pred={result.predicted_label} "
                f"({top[1]:.2f})  raw_max_abs={result.raw_max_abs:.1f}"
            )
        else:
            worst = result.worst_channel_name or "n/a"
            worst_value = (
                f"{result.worst_channel_value:.1f}"
                if isinstance(result.worst_channel_value, (int, float))
                and np.isfinite(result.worst_channel_value)
                else "n/a"
            )
            metric = result.worst_channel_metric or "—"
            print(
                f"[window {result.index}/{result.total}] "
                f"REJECTED  reason={result.reason}  "
                f"samples={result.samples_collected}  "
                f"worst_ch={worst} ({metric}={worst_value})"
            )

    try:
        report = run_focus_session(
            minutes=args.minutes,
            window_seconds=args.seconds,
            num_channels=args.channels,
            serial_port=args.serial_port,
            artifact_path=args.model_path,
            artifact_threshold=args.threshold,
            on_window=_terminal_callback,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}")
        return

    _print_session_report(report)


if __name__ == "__main__":
    main()
