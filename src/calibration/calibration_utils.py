"""Per-subject calibration layer on top of the general focus model.

The calibration math is deliberately simple and transparent so it can
be inspected and tweaked without touching the main XGBoost pipeline:

* Each label gets a centroid (mean) and spread (std) vector over the
  exact same feature columns used by the trained model.
* A live feature vector ``x`` is compared to every centroid using a
  z-normalized distance:

      distance_L = sqrt( mean_i ( (x_i - mu_{i,L}) / max(sigma_{i,L}, EPS) )^2 )

* Those distances are turned into a probability distribution via
  ``softmax(-distance)``, which is exactly ``similarity = exp(-d)``
  followed by normalization.

The module is intentionally side-effect free and has **no Streamlit
or BrainFlow imports**, so it can be unit tested or used from other
scripts without pulling in heavy dependencies.

Profiles are stored as JSON at
``training_recordings/calibration_profiles/<subject_id>_calibration.json``;
when overwriting an existing profile, the previous version is copied
to ``training_recordings/calibration_profiles/backup/`` first.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


DEFAULT_PROFILE_DIR = Path("training_recordings/calibration_profiles")
DEFAULT_BACKUP_DIR = DEFAULT_PROFILE_DIR / "backup"

CALIBRATION_LABELS: tuple[str, ...] = ("focus", "medium", "not_focus")
DEFAULT_METHOD = "nearest_centroid_normalized"

EPS = 1e-9
MIN_RECOMMENDED_WINDOWS = 3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CalibrationSample:
    """One accepted calibration window."""

    label: str
    features: dict[str, float]
    raw_max_abs: float | None = None
    timestamp_utc: str = field(default_factory=utc_now)
    model_prediction: str | None = None
    model_probabilities: dict[str, float] | None = None
    reason: str = "accepted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "features": dict(self.features),
            "raw_max_abs": self.raw_max_abs,
            "timestamp_utc": self.timestamp_utc,
            "model_prediction": self.model_prediction,
            "model_probabilities": (
                dict(self.model_probabilities)
                if self.model_probabilities is not None
                else None
            ),
            "reason": self.reason,
        }


@dataclass
class CalibrationProfile:
    """Per-subject calibration profile."""

    subject_id: str
    method: str
    feature_cols: list[str]
    labels: list[str]
    centroids: dict[str, list[float]]
    spreads: dict[str, list[float]]
    counts: dict[str, int]
    created_at: str
    model_artifact_path: str | None = None
    model_class_names: list[str] | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "method": self.method,
            "feature_cols": list(self.feature_cols),
            "labels": list(self.labels),
            "centroids": {k: list(v) for k, v in self.centroids.items()},
            "spreads": {k: list(v) for k, v in self.spreads.items()},
            "counts": dict(self.counts),
            "created_at": self.created_at,
            "model_artifact_path": self.model_artifact_path,
            "model_class_names": (
                list(self.model_class_names)
                if self.model_class_names is not None
                else None
            ),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationProfile":
        required = {
            "subject_id", "method", "feature_cols", "labels",
            "centroids", "spreads", "counts", "created_at",
        }
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(
                f"Calibration profile JSON is missing keys: {sorted(missing)}"
            )
        return cls(
            subject_id=str(payload["subject_id"]),
            method=str(payload["method"]),
            feature_cols=list(payload["feature_cols"]),
            labels=list(payload["labels"]),
            centroids={k: list(v) for k, v in dict(payload["centroids"]).items()},
            spreads={k: list(v) for k, v in dict(payload["spreads"]).items()},
            counts={k: int(v) for k, v in dict(payload["counts"]).items()},
            created_at=str(payload["created_at"]),
            model_artifact_path=payload.get("model_artifact_path"),
            model_class_names=(
                list(payload["model_class_names"])
                if payload.get("model_class_names") is not None
                else None
            ),
            notes=str(payload.get("notes") or ""),
        )


# ---------------------------------------------------------------------------
# Build / save / load
# ---------------------------------------------------------------------------


def _features_to_vector(
    features: Mapping[str, float],
    feature_cols: Iterable[str],
) -> list[float]:
    """Reindex a feature mapping to the artifact's exact feature_cols order."""

    missing = [c for c in feature_cols if c not in features]
    if missing:
        raise ValueError(
            "Feature dict is missing columns required by the model artifact: "
            + ", ".join(missing[:8])
            + ("…" if len(missing) > 8 else "")
        )
    return [float(features[c]) for c in feature_cols]


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def _std(values: list[float], mean: float) -> float:
    if len(values) <= 1:
        return 0.0
    sq = sum((v - mean) * (v - mean) for v in values)
    return math.sqrt(sq / len(values))


def build_calibration_profile(
    *,
    subject_id: str,
    samples_by_label: Mapping[str, list[CalibrationSample]],
    feature_cols: list[str],
    model_artifact_path: str | None = None,
    model_class_names: list[str] | None = None,
    labels: Iterable[str] = CALIBRATION_LABELS,
    notes: str = "",
) -> CalibrationProfile:
    """Compute centroids / spreads / counts per label.

    Raises ``ValueError`` if any label has zero accepted samples.
    """

    if not subject_id or not subject_id.strip():
        raise ValueError("Subject ID must not be empty.")
    if not feature_cols:
        raise ValueError("feature_cols must not be empty.")

    labels_list = list(labels)
    missing_labels = [
        l for l in labels_list if not samples_by_label.get(l)
    ]
    if missing_labels:
        raise ValueError(
            "Cannot build calibration profile because the following label(s) "
            "have zero accepted windows: " + ", ".join(missing_labels)
        )

    centroids: dict[str, list[float]] = {}
    spreads: dict[str, list[float]] = {}
    counts: dict[str, int] = {}

    for label in labels_list:
        samples = samples_by_label.get(label, [])
        counts[label] = len(samples)
        vectors = [_features_to_vector(s.features, feature_cols) for s in samples]
        n_features = len(feature_cols)
        # Per-feature mean / std across the accepted windows for this label.
        per_feature_means: list[float] = []
        per_feature_stds: list[float] = []
        for i in range(n_features):
            column = [v[i] for v in vectors]
            mean_i = _mean(column)
            std_i = _std(column, mean_i)
            per_feature_means.append(mean_i)
            per_feature_stds.append(std_i)
        centroids[label] = per_feature_means
        spreads[label] = per_feature_stds

    return CalibrationProfile(
        subject_id=subject_id.strip(),
        method=DEFAULT_METHOD,
        feature_cols=list(feature_cols),
        labels=labels_list,
        centroids=centroids,
        spreads=spreads,
        counts=counts,
        created_at=utc_now(),
        model_artifact_path=str(model_artifact_path) if model_artifact_path else None,
        model_class_names=(
            list(model_class_names) if model_class_names is not None else None
        ),
        notes=notes,
    )


def _backup_existing(path: Path, backup_dir: Path) -> Path | None:
    if not path.exists():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"{path.stem}_{stamp}{path.suffix}"
    shutil.copy2(path, backup_path)
    return backup_path


def save_profile(
    profile: CalibrationProfile,
    path: Path | str | None = None,
    *,
    backup_dir: Path | str | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Persist ``profile`` to disk.

    Returns ``{"path": ..., "backup": ...}`` so the caller can show the
    user where things landed. If ``overwrite`` is ``False`` and the
    target file already exists, raises ``FileExistsError``.
    """

    if path is None:
        path = DEFAULT_PROFILE_DIR / f"{profile.subject_id}_calibration.json"
    path = Path(path)

    if backup_dir is None:
        backup_dir = DEFAULT_BACKUP_DIR
    backup_dir = Path(backup_dir)

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Profile already exists at {path}. "
            "Use overwrite=True to replace it."
        )

    backup_path = _backup_existing(path, backup_dir)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(profile.to_dict(), f, indent=2, sort_keys=False)
    tmp_path.replace(path)

    return {
        "path": path,
        "backup": backup_path,
    }


def load_profile(path: Path | str) -> CalibrationProfile:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No calibration profile found at {p}.")
    with open(p, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return CalibrationProfile.from_dict(payload)


def find_profile_path(
    subject_id: str,
    profile_dir: Path | str | None = None,
) -> Path:
    base = Path(profile_dir) if profile_dir is not None else DEFAULT_PROFILE_DIR
    return base / f"{subject_id.strip()}_calibration.json"


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def validate_profile_against_artifact(
    profile: CalibrationProfile,
    feature_cols: list[str],
    class_names: list[str] | None = None,
) -> None:
    """Raise a clear error when profile <-> artifact features don't match."""

    if list(profile.feature_cols) != list(feature_cols):
        raise ValueError(
            "Calibration profile feature_cols do not match the model "
            "artifact feature_cols. The profile must be rebuilt against "
            "the same model. "
            f"profile_features={len(profile.feature_cols)}, "
            f"artifact_features={len(feature_cols)}."
        )
    if class_names is not None:
        unknown = [c for c in profile.labels if c not in class_names]
        if unknown:
            raise ValueError(
                "Profile contains labels that are not in the model's "
                f"class_names: {unknown}."
            )


def predict_with_profile(
    features: Mapping[str, float],
    profile: CalibrationProfile,
) -> tuple[str, dict[str, float], dict[str, float]]:
    """Compute calibrated label, probabilities, and raw distances.

    Returns ``(label, probabilities, distances)``.
    """

    if not profile.labels:
        raise ValueError("Calibration profile has no labels.")

    x = _features_to_vector(features, profile.feature_cols)
    n_features = len(profile.feature_cols)

    distances: dict[str, float] = {}
    for label in profile.labels:
        centroid = profile.centroids.get(label)
        spread = profile.spreads.get(label)
        if centroid is None or spread is None:
            raise ValueError(
                f"Profile is missing centroid/spread for label '{label}'."
            )
        if len(centroid) != n_features or len(spread) != n_features:
            raise ValueError(
                f"Profile centroid/spread length mismatch for label '{label}': "
                f"got {len(centroid)}/{len(spread)}, expected {n_features}."
            )

        total = 0.0
        for i in range(n_features):
            denom = spread[i]
            if not math.isfinite(denom) or denom <= EPS:
                denom = EPS
            diff = (x[i] - centroid[i]) / denom
            total += diff * diff
        distances[label] = math.sqrt(total / n_features)

    similarities = {
        label: math.exp(-d) for label, d in distances.items()
    }
    total_sim = sum(similarities.values())
    if total_sim <= 0 or not math.isfinite(total_sim):
        uniform = 1.0 / len(profile.labels)
        probabilities = {label: uniform for label in profile.labels}
    else:
        probabilities = {
            label: float(similarities[label] / total_sim)
            for label in profile.labels
        }

    predicted = max(probabilities.items(), key=lambda kv: kv[1])[0]
    return predicted, probabilities, distances


# ---------------------------------------------------------------------------
# Convenience helpers for higher-level tooling
# ---------------------------------------------------------------------------


def class_warnings(
    counts: Mapping[str, int],
    *,
    min_recommended: int = MIN_RECOMMENDED_WINDOWS,
) -> list[str]:
    warnings: list[str] = []
    for label, count in counts.items():
        if count == 0:
            warnings.append(f"Label '{label}' has zero accepted windows.")
        elif count < min_recommended:
            warnings.append(
                f"Label '{label}' has only {count} accepted window(s); "
                f"recommend at least {min_recommended} for a stable centroid."
            )
    return warnings


def serialize_samples(samples: Iterable[CalibrationSample]) -> list[dict[str, Any]]:
    return [s.to_dict() for s in samples]
