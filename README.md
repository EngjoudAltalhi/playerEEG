# Enhancing Esports Performance via EEG Feedback

EEG-based player focus analysis and decision support for esports performance monitoring.

This project combines:
- a reproducible EEG classification pipeline
- a saved deployment model for player focus analysis
- a Streamlit dashboard for player-level insights
- project documentation and report-generation scripts

The current workflow uses real EEG data from processed match sessions and compares exactly three machine-learning models:
- `RandomForestClassifier`
- `SVC`
- `XGBClassifier`

## Project Goal

The goal of this project is to estimate a player's focus state from EEG band-power features and turn those predictions into practical, coaching-style decision support.

The system is designed to support use cases such as:
- identifying whether a player appears focused before or during play
- monitoring mental readiness using EEG-derived signals
- supporting future readiness layers like:
  - Ready to Play
  - Play with Caution
  - Needs Reset / Needs Rest

This is a performance-monitoring project, not a medical diagnostic system.

## Current Project Status

The repository currently supports:
- model comparison on the EEG dataset
- saved deployment artifact for `Focus`
- per-player dashboard analysis
- technical explanation and report generation

The preferred deployment model is currently **XGBoost** for focus analysis, because it offered the strongest discrimination performance (`ROC-AUC`) in the current comparison, even though **SVM achieved the highest F1-score**.

## Repository Structure

After the May 2026 Phase-1 refactor, the active live-workflow modules
live under `src/` while the dashboard entry points and the terminal
training/data-collection scripts stay in the project root.

```text
PlayerEEG/
├── app.py                                  # Streamlit dashboard (main entry point)
├── calibration_dashboard.py                # Backup standalone launcher (calibration)
├── streamlit_focus_app.py                  # Backup standalone launcher (real-time focus)
│
├── eeg_focus_pipeline_fixed.py             # Data collection / windowing CLI (root)
├── train_3class_subject_general.py         # Script that trained the current general model (root)
│
├── EEG_Project_Explanation.md
├── README.md
├── requirements.txt
│
├── src/                                    # All reusable live-workflow modules
│   ├── __init__.py
│   │
│   ├── dashboard/
│   │   ├── calibration_ui.py               # Calibration page UI (used by app.py)
│   │   └── realtime_focus_ui.py            # Real-Time Focus + IMU panel UI
│   │
│   ├── calibration/
│   │   └── calibration_utils.py            # Profile build / save / load / predict
│   │
│   ├── realtime/
│   │   └── focus_realtime_predictor.py     # LiveFocusPredictor (Knight Board + XGB)
│   │
│   ├── hardware/
│   │   ├── knight_board_init.py            # NeuroPawn Knight Board / BrainFlow wrapper
│   │   └── imu_head_visualizer.py          # Standalone 3D IMU viewer (launched via subprocess)
│   │
│   ├── training/
│   │   └── focus_xgboost_trainer.py        # Training CLI + shared feature constants
│   │
│   └── analysis/
│       ├── player_analysis.py              # Offline player-level inference
│       └── data_loader.py                  # Shared EEG loading / preprocessing
│
├── archive/                                # REFERENCE ONLY - do not import from here
│   ├── backups/                            # Timestamped *_backup_*.py snapshots
│   ├── old_training_scripts/               # compare_models.py, train_3class_now.py,
│   │                                       # run_xgboost_only.py (superseded)
│   ├── diagnose_generalization.py
│   ├── simulate_realtime.py
│   ├── train_models.py
│   └── train_advanced.py
│
├── training_recordings/                    # Live data + models + profiles (do not edit by hand)
│   ├── model_features.csv                  # Bandpower features per accepted window
│   ├── focus_xgb_3class_subject_general.joblib   # Current general model
│   ├── focus_xgb_3class_now.joblib                # Older 3-class model (kept)
│   ├── focus_xgb_model.joblib                     # Original 2-class model (kept)
│   ├── calibration_profiles/               # Per-subject calibration JSON
│   │   └── backup/                         # Auto-backup of overwritten profiles
│   ├── raw_windows/
│   ├── filtered_windows/
│   ├── rejected_windows.csv
│   └── backup/
│
├── eeg_data/                               # Processed offline EEG sessions
├── model_output_comparison/                # Offline-mode model artifacts + plots
└── assets/                                 # Dashboard hero PNG
```

### What lives where

* **Project root** — only entry points: the main dashboard `app.py`,
  the two backup launchers, and the two terminal scripts you still run
  by hand (`eeg_focus_pipeline_fixed.py` for data collection,
  `train_3class_subject_general.py` for training the general model).
* **`src/`** — every reusable module imported by the live workflow.
  Always launch the dashboard from the project root so `src/` is on
  `sys.path[0]` and `from src.*` imports resolve cleanly.
* **`archive/`** — reference only. After the Phase-1 refactor the
  archived scripts (which were written against the old flat layout
  using `from data_loader import …`, `from knight_board_init import …`,
  etc.) may need their imports patched to point at `src.*` before they
  will run. They are kept for historical reference / debugging, not for
  daily use.

## Data Overview

Processed session data is stored under `eeg_data/sessions/`.

Each session contains:
- `band_power.csv`
  - EEG band-power features over time
- `metrics.csv`
  - continuous cognitive targets such as `Focus`, `Stress`, `Engagement`
- `meta_info.json`
  - metadata used to build stable player IDs

The shared loader in `data_loader.py`:
- reads all session folders
- aligns targets to EEG timestamps
- optionally adds temporal rolling features
- optionally applies per-session normalization
- returns:
  - a combined dataframe
  - ordered `feature_columns`

## Model Comparison Workflow

The comparison script is:

```bash
python3 compare_models.py
```

### What it does

- loads EEG data through `load_all_sessions()`
- builds a classification task for one target at a time
- compares:
  - Random Forest
  - SVM
  - XGBoost
- evaluates with cross-subject validation using `GroupKFold` on `player_id`
- computes:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
- saves:
  - `results_summary.csv`
  - `model_comparison.json`
  - confusion matrices
  - `selected_model_focus.joblib`

### Label handling

The original `Focus` target is continuous.

For classification:
- the training fold median is used as the threshold
- labels are binarized as:
  - `1` if `Focus > threshold`
  - `0` otherwise

This is done fold-by-fold to avoid leakage during evaluation.

## Current Results Snapshot

From `model_output_comparison/results_summary.csv` for `Focus`:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| RandomForest | 0.5827 | 0.6023 | 0.5212 | 0.5310 | 0.6301 |
| SVM | 0.6010 | 0.5773 | 0.6482 | 0.6083 | 0.6378 |
| XGBoost | 0.5887 | 0.5981 | 0.5688 | 0.5592 | 0.6453 |

### Interpretation

- **Best F1 model:** `SVM`
- **Preferred deployment model:** `XGBoost`

Why XGBoost is selected for deployment:
- this project is intended to support probability-aware decision making
- ROC-AUC is especially relevant for ranking and threshold-based readiness logic
- XGBoost achieved the strongest discrimination performance in the current experiment

## Streamlit Dashboard

Launch the dashboard with:

```bash
streamlit run app.py
```

The sidebar exposes four dashboard modes:

- **Offline Analysis** — the original player-level focus dashboard
  (uses `model_output_comparison/selected_model_focus.joblib`).
- **Real-Time Focus Analysis** — XGBoost training + live 1-minute focus
  session on the NeuroPawn Knight Board.
- **Calibration** *(new)* — short per-subject calibration on top of the
  general model (focus / medium / not_focus), then a calibrated live
  test. See **Per-subject calibration** below.
- **IMU Visualizer** — non-blocking launcher for the standalone IMU 3D
  head visualizer.

### Important model and data paths

| Purpose | Path |
|---|---|
| Current general model (live + calibration) | `training_recordings/focus_xgb_3class_subject_general.joblib` |
| Training feature table | `training_recordings/model_features.csv` |
| Per-subject calibration profiles | `training_recordings/calibration_profiles/<subject_id>_calibration.json` |
| Offline-mode model | `model_output_comparison/selected_model_focus.joblib` |

### Offline analysis features

- select a real player from the dataset
- run focus analysis using the saved model
- view:
  - player ID
  - sample count
  - session count
  - accuracy
  - focus ratio
  - focused vs not-focused counts
  - final player status
- receive coaching-style recommendations based on the result

### Per-subject calibration

The general model does not generalize perfectly to a new user. The
**Calibration** mode in the main dashboard lets you record a short
supervised calibration on top of the existing model:

1. In the sidebar set `Subject ID` (e.g. `subject_03`), the model
   artifact path, the serial port, and the per-label window count
   (default `6` × `10 s`).
2. Press **Record focus**, then **Record medium**, then
   **Record not_focus**. Each button collects accepted windows live
   through the existing `LiveFocusPredictor`; rejected windows are
   listed in an expander with the rejection reason and worst channel.
3. Press **Save Calibration Profile** to write
   `training_recordings/calibration_profiles/<subject_id>_calibration.json`.
   If the file already exists, tick *Allow overwrite (with backup)* —
   the previous file is timestamped and copied to
   `training_recordings/calibration_profiles/backup/`.
4. Press **Run Calibrated Live Test** to compare the general model
   prediction side-by-side with the calibrated nearest-centroid
   prediction.

> If you prefer a standalone window, the backup launcher
> `streamlit run calibration_dashboard.py` renders the same UI.
> The supported launcher is still `streamlit run app.py` (Calibration mode).

### Real-Time Focus Analysis mode

- preview `training_recordings/model_features.csv`, including the
  quality-filter outcome and class distribution after applying the
  configurable `raw_max_abs` threshold
- train or retrain an XGBoost focus classifier (`focus`, `medium`,
  `not_focus`) with one click; the artifact is saved to
  `training_recordings/focus_xgb_model.joblib`
- run a live 1-minute Knight Board session split into 5-second windows
  with a progress bar, accepted / rejected counters, latest probability
  chart, raw amplitude, and rejection reasons
- get a final report containing the focus decision, confidence, vote
  counts, average probabilities, valid window ratio, signal-quality
  summary, and an interpretation that downgrades to a warning when the
  valid window ratio falls below 60%
- launch the IMU 3D head visualizer from within the same page

CLI helpers for the same workflow:

```bash
# Train the focus XGBoost classifier (writes training_recordings/focus_xgb_model.joblib)
python3 -m src.training.focus_xgboost_trainer --csv training_recordings/model_features.csv --threshold 60000

# Run a 1-minute live session from the terminal
python3 -m src.realtime.focus_realtime_predictor --minutes 1 --seconds 5 --channels 8 \
    --serial-port /dev/cu.usbmodemFX2348N1
```

The two terminal scripts that stay in the project root are run as before:

```bash
# Data collection / windowing (still in root)
python3 eeg_focus_pipeline_fixed.py …

# Train the current general 3-class model (still in root)
python3 train_3class_subject_general.py
```

> The standalone `streamlit_focus_app.py` exists only as a backup that
> imports the same UI module. Prefer `streamlit run app.py`.

### Final status logic

The dashboard uses the saved model to predict focused/not-focused samples for the selected player.

Status is determined by predicted focus ratio:
- `Focused` if ratio `>= 0.60`
- `Moderate` if ratio `>= 0.45` and `< 0.60`
- `Not Focused` if ratio `< 0.45`

### Dashboard architecture

The dashboard reuses existing project components:
- `app.py`
  - UI and layout
- `player_analysis.py`
  - player-level inference and recommendation logic
- `data_loader.py`
  - EEG preprocessing and session loading
- `model_output_comparison/selected_model_focus.joblib`
  - saved deployment artifact

## Reports and Documentation

Generate the model-selection PDF report:

```bash
python3 generate_xgboost_report.py
```

This produces:
- `model_output_comparison/xgboost_final_selection_report.pdf`

Generate the technical explanation documents:

```bash
python3 generate_project_explanation.py
```

This produces:
- `EEG_Project_Explanation.md`
- `EEG_Project_Explanation.pdf`

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Current dependencies:
- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `joblib`
- `xgboost`
- `streamlit`
- `brainflow` *(required for the Real-Time Focus Analysis and IMU modes)*

## Recommended Usage Order

```bash
# 1) Install dependencies
pip install -r requirements.txt

# 2) Regenerate comparison outputs if needed
python3 compare_models.py

# 3) Run the dashboard
streamlit run app.py
# 4) Generate project report(s)
python3 generate_xgboost_report.py
python3 generate_project_explanation.py
```

## Archived Scripts

`archive/` contains scripts that are **not** part of the supported
workflow. They are kept for reference and historical debugging only.
Do not import from `archive/` in the live code path.

```text
archive/
├── backups/                            # timestamped *_backup_*.py snapshots
│   ├── eeg_focus_pipeline_fixed_backup_*.py
│   ├── eeg_focus_pipeline_fixed_before_quality_debug_*.py
│   ├── focus_realtime_predictor_backup_*.py
│   ├── focus_xgboost_trainer_backup_*.py
│   └── realtime_focus_ui_backup_*.py
│
├── old_training_scripts/               # superseded experiment / training scripts
│   ├── compare_models.py               # old 3-model Kaggle-style comparison
│   ├── train_3class_now.py             # replaced by train_3class_subject_general.py
│   └── run_xgboost_only.py             # old single-player XGBoost smoke test
│
├── train_models.py                     # legacy multi-output regressor experiments
├── train_advanced.py                   # legacy CatBoost experiments
├── diagnose_generalization.py          # legacy cross-subject diagnostic
└── simulate_realtime.py                # legacy synthetic live-feed simulator
```

Most of these expect to be run from the project root with the package
root on `PYTHONPATH`. After the Phase-1 refactor, several of them also
need their imports patched (e.g. `from data_loader import …` →
`from src.analysis.data_loader import …`, `from knight_board_init import
…` → `from src.hardware.knight_board_init import …`). For example, to
re-generate the offline-mode comparison artifacts with the archived
`compare_models.py`, you would first patch its imports, then run:

```bash
PYTHONPATH=. python3 archive/old_training_scripts/compare_models.py
```

> **Do not use archived scripts unless you are debugging old experiments.**
> The current daily workflow is `streamlit run app.py` plus the active
> terminal scripts (`eeg_focus_pipeline_fixed.py`,
> `train_3class_subject_general.py`, and the moved CLIs
> `python3 -m src.training.focus_xgboost_trainer` /
> `python3 -m src.realtime.focus_realtime_predictor`).

## Notes

- The current saved deployment model is `model_output_comparison/selected_model_focus.joblib`.
- The dashboard and player analysis depend on this artifact being available.
- Session normalization is an offline simplification and may differ from a strict real-time setup.
- The repository includes processed EEG session data used by the current workflow.

## License / Ownership

Add your preferred license and authorship details here if you want to publish the repository publicly.
