from __future__ import annotations

import base64
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.calibration_ui import render_calibration_page
from src.analysis.player_analysis import analyze_player, get_available_players, load_focus_artifact, load_focus_dataframe
from src.dashboard.realtime_focus_ui import render_imu_panel, render_realtime_focus_page


RESULTS_JSON_PATH = Path("model_output_comparison/model_comparison.json")
HERO_IMAGE_CANDIDATES = (
    Path("assets/brain_controller_transparent.png"),
    Path(
        "/Users/itzsl/.cursor/projects/Users-itzsl-Desktop-PlayerEEG/assets/"
        "brain_controller_transparent-2d96491e-153f-4a5e-a0f3-232f1136ae5b.png"
    ),
)
IMU_VISUALIZER_SCRIPT = Path(__file__).resolve().parent / "src" / "hardware" / "imu_head_visualizer.py"
IMU_PROCESS_STATE_KEY = "imu_visualizer_process"
_PROJECT_ROOT = Path(__file__).resolve().parent
IMU_STDOUT_LOG = _PROJECT_ROOT / "training_recordings" / "imu_visualizer_stdout.log"
IMU_STDERR_LOG = _PROJECT_ROOT / "training_recordings" / "imu_visualizer_stderr.log"
IMU_DEFAULT_SERIAL_PORT = "/dev/cu.usbmodemFX2348N1"
IMU_STARTUP_PROBE_SECONDS = 1.5


st.set_page_config(
    page_title="Player Focus Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #07111f;
            --bg-panel: rgba(9, 18, 34, 0.84);
            --bg-card: rgba(12, 22, 40, 0.92);
            --bg-card-soft: rgba(15, 28, 48, 0.70);
            --border: rgba(148, 163, 184, 0.14);
            --border-strong: rgba(148, 163, 184, 0.20);
            --text-main: #f8fafc;
            --text-soft: #cbd5e1;
            --text-muted: #8da2bf;
            --accent: #5ab2ff;
            --accent-soft: rgba(90, 178, 255, 0.16);
            --accent-2: #7c9cff;
            --success: #36c98d;
            --warning: #f5bf5a;
            --danger: #eb6b73;
            --shadow: 0 24px 60px rgba(0, 0, 0, 0.28);
            --radius-xl: 26px;
            --radius-lg: 20px;
            --radius-md: 16px;
            --radius-sm: 12px;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(90, 178, 255, 0.10), transparent 28%),
                radial-gradient(circle at top right, rgba(124, 156, 255, 0.08), transparent 26%),
                linear-gradient(180deg, #07111f 0%, #0a1425 46%, #08101d 100%);
            color: var(--text-main);
        }
        .block-container {
            max-width: 1320px;
            padding-top: 1.9rem;
            padding-bottom: 2.8rem;
        }
        .app-shell {
            display: flex;
            flex-direction: column;
            gap: 1.85rem;
        }
        .first-screen {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #081120 0%, #0a1423 100%);
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.35rem;
        }
        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            color: var(--text-main);
            letter-spacing: 0.01em;
        }
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stButton label {
            color: var(--text-soft);
        }
        [data-testid="stSidebar"] .stSelectbox > div > div {
            background: rgba(11, 20, 37, 0.92);
            border: 1px solid var(--border-strong);
            border-radius: 14px;
        }
        [data-testid="stSidebar"] .stButton > button {
            background: linear-gradient(135deg, #54aaf6 0%, #6f8ef7 100%);
            color: white;
            border: none;
            border-radius: 14px;
            font-weight: 700;
            min-height: 2.9rem;
            box-shadow: 0 12px 28px rgba(90, 178, 255, 0.22);
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            filter: brightness(1.04);
        }
        .dashboard-hero {
            position: relative;
            overflow: hidden;
            padding: 1.5rem;
            border-radius: var(--radius-xl);
            background:
                radial-gradient(circle at 20% 20%, rgba(56, 189, 248, 0.12), transparent 22%),
                radial-gradient(circle at 80% 16%, rgba(168, 85, 247, 0.14), transparent 20%),
                linear-gradient(135deg, #0f172a 0%, #020617 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,0.05),
                0 24px 56px rgba(2, 6, 23, 0.48);
        }
        .dashboard-hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.01));
            pointer-events: none;
        }
        .hero-grid {
            position: relative;
            z-index: 1;
            display: grid;
            grid-template-columns: minmax(0, 1fr);
            gap: 1.75rem;
            align-items: center;
        }
        .dashboard-hero::after {
            content: "";
            position: absolute;
            left: 50%;
            bottom: -120px;
            transform: translateX(-50%);
            width: 360px;
            height: 220px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(59,130,246,0.18), transparent 68%);
            pointer-events: none;
            filter: blur(10px);
        }
        .hero-copy {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            animation: heroFadeScale 0.85s ease-out both;
        }
        .hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #cde6ff;
            background: rgba(90, 178, 255, 0.10);
            border: 1px solid rgba(90, 178, 255, 0.18);
            padding: 0.45rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.95rem;
            width: fit-content;
            backdrop-filter: blur(14px);
        }
        .hero-title {
            font-size: clamp(2rem, 5vw, 3.3rem);
            line-height: 1.1;
            font-weight: 800;
            color: var(--text-main);
            margin-bottom: 0.75rem;
            letter-spacing: -0.03em;
            max-width: 840px;
        }
        .hero-main-subtitle {
            font-size: clamp(1rem, 2vw, 1.1rem);
            line-height: 1.65;
            color: #d4e4f7;
            margin-bottom: 1.2rem;
            max-width: 700px;
        }
        .hero-visual-wrap {
            position: relative;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 260px;
            animation: heroFadeScale 1s ease-out both;
        }
        .hero-glow {
            position: absolute;
            width: min(66vw, 420px);
            height: min(66vw, 420px);
            border-radius: 999px;
            background:
                radial-gradient(circle, rgba(59, 130, 246, 0.28) 0%, rgba(59, 130, 246, 0.08) 38%, transparent 68%),
                radial-gradient(circle at 70% 35%, rgba(168, 85, 247, 0.30) 0%, rgba(168, 85, 247, 0.08) 36%, transparent 70%);
            filter: blur(18px);
            opacity: 0.95;
            pointer-events: none;
        }
        .hero-visual-card {
            position: relative;
            z-index: 1;
            display: flex;
            justify-content: center;
            align-items: center;
            width: min(100%, 520px);
            min-height: 250px;
            padding: 1.2rem;
            border-radius: 28px;
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.44), rgba(15, 23, 42, 0.18));
            border: 1px solid rgba(148, 163, 184, 0.14);
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,0.06),
                0 18px 40px rgba(2, 6, 23, 0.45);
            backdrop-filter: blur(14px);
        }
        .hero-visual-image {
            display: block;
            width: min(100%, 420px);
            max-width: 100%;
            height: auto;
            object-fit: contain;
            filter:
                drop-shadow(0 0 18px rgba(56, 189, 248, 0.22))
                drop-shadow(0 0 34px rgba(168, 85, 247, 0.18))
                drop-shadow(0 20px 30px rgba(15, 23, 42, 0.35));
        }
        .hero-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 0.35rem;
            justify-content: center;
        }
        .hero-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.56rem 0.8rem;
            border-radius: 14px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(148,163,184,0.15);
            color: var(--text-soft);
            font-size: 0.86rem;
            backdrop-filter: blur(12px);
        }
        .layout-section {
            background: linear-gradient(180deg, rgba(12, 21, 39, 0.88), rgba(9, 17, 31, 0.82));
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 1.3rem 1.35rem;
            box-shadow: 0 10px 22px rgba(0, 0, 0, 0.11);
        }
        .dashboard-card {
            background: linear-gradient(180deg, rgba(14, 25, 44, 0.96), rgba(10, 18, 34, 0.92));
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 1.25rem 1.25rem 1.2rem 1.25rem;
            box-shadow: 0 10px 20px rgba(0, 0, 0, 0.10);
            min-height: 142px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .metric-label {
            color: var(--text-muted);
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.55rem;
        }
        .metric-value {
            color: var(--text-main);
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.03;
            letter-spacing: -0.03em;
        }
        .metric-sub {
            color: var(--text-soft);
            font-size: 0.88rem;
            margin-top: 0.6rem;
            line-height: 1.45;
        }
        .section-card {
            background: linear-gradient(180deg, rgba(12, 21, 39, 0.92), rgba(9, 17, 31, 0.84));
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 1.35rem 1.35rem 1.2rem 1.35rem;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.14);
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 0.25rem;
            letter-spacing: -0.01em;
        }
        .section-caption {
            font-size: 0.93rem;
            color: var(--text-soft);
            line-height: 1.55;
        }
        .status-box {
            position: relative;
            overflow: hidden;
            border-radius: 24px;
            padding: 1.55rem 1.6rem;
            border: 1px solid rgba(255,255,255,0.10);
            min-height: 198px;
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.16);
        }
        .status-focused {
            background: linear-gradient(135deg, rgba(12, 60, 49, 0.95), rgba(7, 42, 34, 0.88));
        }
        .status-moderate {
            background: linear-gradient(135deg, rgba(72, 49, 10, 0.94), rgba(49, 34, 8, 0.88));
        }
        .status-not-focused {
            background: linear-gradient(135deg, rgba(70, 23, 29, 0.94), rgba(48, 16, 22, 0.88));
        }
        .status-focused::after,
        .status-moderate::after,
        .status-not-focused::after {
            content: "";
            position: absolute;
            right: -26px;
            top: -26px;
            width: 130px;
            height: 130px;
            border-radius: 999px;
            opacity: 0.35;
        }
        .status-focused::after {
            background: radial-gradient(circle, rgba(54,201,141,0.55), transparent 68%);
        }
        .status-moderate::after {
            background: radial-gradient(circle, rgba(245,191,90,0.55), transparent 68%);
        }
        .status-not-focused::after {
            background: radial-gradient(circle, rgba(235,107,115,0.50), transparent 68%);
        }
        .status-title {
            font-size: 0.82rem;
            color: rgba(226, 232, 240, 0.88);
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.55rem;
        }
        .status-value {
            font-size: 2.2rem;
            font-weight: 800;
            color: white;
            margin-bottom: 0.35rem;
            letter-spacing: -0.03em;
        }
        .status-sub {
            color: #e2e8f0;
            font-size: 1rem;
            line-height: 1.55;
            max-width: 560px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.5rem 0.78rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.08);
            color: white;
            font-size: 0.88rem;
            margin-top: 0.95rem;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .insight-box {
            background: linear-gradient(180deg, rgba(14, 23, 40, 0.96), rgba(11, 19, 34, 0.92));
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 1.3rem 1.3rem 1.15rem 1.3rem;
            min-height: 198px;
            box-shadow: 0 12px 24px rgba(0, 0, 0, 0.12);
            margin-bottom: 1rem;
        }
        .insight-label {
            color: var(--text-muted);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            margin-bottom: 0.6rem;
        }
        .insight-value {
            color: var(--text-main);
            font-size: 2.2rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-bottom: 0.45rem;
        }
        .insight-copy {
            color: var(--text-soft);
            font-size: 0.94rem;
            line-height: 1.55;
        }
        .recommendation-item {
            background: linear-gradient(180deg, rgba(16, 29, 48, 0.92), rgba(11, 21, 37, 0.88));
            border: 1px solid rgba(148,163,184,0.14);
            border-radius: 15px;
            padding: 1rem 1.05rem;
            margin-bottom: 0.9rem;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.02);
        }
        .recommendation-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 0.8rem;
        }
        .control-card {
            min-height: 164px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .status-grid-card {
            min-height: 100%;
        }
        .stack-gap {
            display: flex;
            flex-direction: column;
            gap: 0.95rem;
        }
        .row-spacer {
            height: 0.45rem;
        }
        .metrics-row {
            display: flex;
            flex-direction: column;
            gap: 0.9rem;
        }
        .top-row-gap {
            margin-top: 0.25rem;
        }
        .sidebar-card {
            background: rgba(255,255,255,0.03);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1rem 0.9rem 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-eyebrow {
            color: #9fcfff;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }
        .sidebar-copy {
            color: var(--text-soft);
            font-size: 0.92rem;
            line-height: 1.55;
        }
        div[data-testid="stDataFrame"] {
            background: rgba(9, 17, 31, 0.72);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 0.45rem;
        }
        div[data-testid="stProgressBar"] > div > div {
            background: linear-gradient(90deg, #5ab2ff 0%, #7c9cff 100%);
        }
        div[data-testid="column"] > div {
            height: 100%;
        }
        div[data-testid="stMetric"] {
            background: transparent;
            border: none;
            padding: 0;
        }
        div[data-testid="stMetricValue"] {
            color: var(--text-main);
        }
        div[data-testid="stMetricLabel"] {
            color: var(--text-soft);
        }
        [data-testid="stMarkdownContainer"] p {
            color: inherit;
        }
        @keyframes heroFadeScale {
            0% {
                opacity: 0;
                transform: translateY(14px) scale(0.97);
            }
            100% {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }
        @media (min-width: 1024px) {
            .dashboard-hero {
                padding: 2.25rem 3rem;
            }
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.2rem;
            }
            .dashboard-hero {
                padding: 1.5rem;
            }
            .hero-grid {
                gap: 1.35rem;
            }
            .hero-visual-wrap {
                min-height: 220px;
            }
            .hero-visual-card {
                width: 100%;
                min-height: 220px;
                padding: 1rem;
            }
            .hero-glow {
                width: min(84vw, 320px);
                height: min(84vw, 320px);
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model_artifact() -> dict:
    return load_focus_artifact()


@st.cache_data(show_spinner=False)
def get_focus_dataframe() -> pd.DataFrame:
    return load_focus_dataframe(get_model_artifact())


@st.cache_data(show_spinner=False)
def get_model_context() -> dict:
    if not RESULTS_JSON_PATH.exists():
        return {}
    with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_metric_card(label: str, value: str, subtext: str) -> None:
    st.markdown(
        f"""
        <div class="dashboard-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom: 0.9rem;">
            <div class="section-title">{title}</div>
            <div class="section-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_panel(status: str, readiness_label: str, focus_ratio: float) -> None:
    status_class = {
        "Focused": "status-focused",
        "Moderate": "status-moderate",
        "Not Focused": "status-not-focused",
    }[status]

    st.markdown(
        f"""
        <div class="status-box {status_class}">
            <div class="status-title">Final Player Status</div>
            <div class="status-value">{status}</div>
            <div class="status-sub">{readiness_label} based on a focus ratio of {focus_ratio:.1%}</div>
            <div class="status-pill">Decision signal derived from model predictions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendations(recommendations: list[str]) -> None:
    st.markdown('<div class="recommendation-title">Coach Insights</div>', unsafe_allow_html=True)
    for recommendation in recommendations:
        st.markdown(
            f'<div class="recommendation-item">{recommendation}</div>',
            unsafe_allow_html=True,
        )


def _resolve_hero_image_path() -> Path | None:
    for candidate in HERO_IMAGE_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _get_hero_image_data_uri() -> str | None:
    image_path = _resolve_hero_image_path()
    if image_path is None:
        return None
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def render_overview_header(model_context: dict) -> None:
    preferred_model = (
        model_context.get("Focus", {}).get("preferred_deployment_model", "XGBoost")
        if model_context
        else "XGBoost"
    )
    hero_image_data_uri = _get_hero_image_data_uri()
    hero_visual = (
        f'<img class="hero-visual-image" src="{hero_image_data_uri}" '
        f'alt="Brain connected to a gaming controller" />'
        if hero_image_data_uri
        else '<div class="hero-chip">Add the transparent hero PNG to render the visual.</div>'
    )
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div class="hero-grid">
                <div class="hero-copy">
                    <div class="hero-eyebrow">
                        EEG Performance Intelligence
                    </div>
                    <div class="hero-title">
                        Enhancing Esports Performance via EEG Feedback
                    </div>
                    <div class="hero-main-subtitle">
                        Real-time cognitive analysis using EEG signals for competitive gaming
                    </div>
                    <div class="hero-chip-row">
                        <div class="hero-chip">Saved deployment model: <strong>{preferred_model}</strong></div>
                        <div class="hero-chip">Real EEG dataset</div>
                        <div class="hero-chip">Coaching-oriented output</div>
                    </div>
                </div>
                <div class="hero-visual-wrap">
                    <div class="hero-glow"></div>
                    <div class="hero-visual-card">
                        {hero_visual}
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_control_panel(selected_player: str, preferred_model: str) -> None:
    st.markdown(
        f"""
        <div class="layout-section control-card">
            <div>
                <div class="section-title">Current Selection</div>
                <div class="section-caption">
                    Player <strong>{selected_player}</strong> is ready for analysis with the saved
                    deployment artifact. The dashboard remains inference-only and preserves the existing ML workflow.
                </div>
            </div>
            <div class="hero-chip-row" style="margin-top: 1rem;">
                <div class="hero-chip">Preferred model: <strong>{preferred_model}</strong></div>
                <div class="hero-chip">Dataset-driven player list</div>
                <div class="hero-chip">Real-time UI summary</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_logic_panel() -> None:
    st.markdown(
        """
        <div class="layout-section control-card">
            <div>
                <div class="section-title">Status Logic</div>
                <div class="section-caption">
                    Final player status is computed from the ratio of focused predictions generated by the saved model.
                </div>
            </div>
            <div class="stack-gap">
                <div class="hero-chip">Focused: 60%+</div>
                <div class="hero-chip">Moderate: 45%-59%</div>
                <div class="hero-chip">Not Focused: below 45%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_top_gap(height_px: int = 28) -> None:
    st.markdown(f'<div style="margin-top: {height_px}px;"></div>', unsafe_allow_html=True)


def render_row_gap() -> None:
    st.markdown('<div style="margin-top: 30px;"></div>', unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Run Player Analysis</div>
            <p style="color: #cbd5e1; margin-bottom: 0.55rem;">
                Select a player and click <strong>Analyze Player</strong> to load the real EEG samples,
                run the saved focus model, and generate an interpretable status with supporting charts.
            </p>
            <p style="color: #8da2bf; margin-bottom: 0;">
                The layout is ready for analysis and will populate with player-level KPIs, trend visuals,
                and coach insights after you run a prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_counts_chart(prediction_counts: pd.DataFrame) -> alt.Chart:
    chart_df = prediction_counts.reset_index().rename(columns={"index": "Prediction"})
    chart_df["color"] = ["#36c98d", "#eb6b73"]
    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=70)
        .encode(
            x=alt.X("Prediction:N", axis=alt.Axis(labelColor="#cbd5e1", title=None)),
            y=alt.Y("Count:Q", axis=alt.Axis(gridColor="rgba(148,163,184,0.12)", labelColor="#cbd5e1", title=None)),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=["Prediction", "Count"],
        )
        .properties(height=280)
        .configure_view(strokeOpacity=0)
        .configure(background="transparent")
    )


def _build_trace_chart(prediction_trace: pd.DataFrame) -> alt.Chart:
    if "focus_probability" in prediction_trace.columns:
        y_field = "focus_probability"
        y_title = "Focus probability"
        color = "#5ab2ff"
    else:
        y_field = "predicted_label"
        y_title = "Predicted label"
        color = "#7c9cff"

    return (
        alt.Chart(prediction_trace)
        .mark_line(color=color, interpolate="monotone", strokeWidth=2.4)
        .encode(
            x=alt.X("sample_index:Q", axis=alt.Axis(labelColor="#cbd5e1", title="Sample index")),
            y=alt.Y(
                f"{y_field}:Q",
                axis=alt.Axis(gridColor="rgba(148,163,184,0.12)", labelColor="#cbd5e1", title=y_title),
                scale=alt.Scale(domain=[0, 1]),
            ),
            tooltip=["session_id", "sample_index", alt.Tooltip(f"{y_field}:Q", format=".3f")],
        )
        .properties(height=280)
        .configure_view(strokeOpacity=0)
        .configure(background="transparent")
    )


def _render_mode_selector() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-eyebrow">Dashboard Mode</div>
                <div class="sidebar-copy">
                    Choose between offline player analysis, the per-subject
                    calibration workflow with live test, or the standalone
                    IMU 3D head visualizer.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        mode = st.radio(
            "Mode",
            options=[
                "Offline Analysis",
                "Calibration & Live Test",
                "IMU Visualizer",
            ],
            index=0,
            label_visibility="collapsed",
            key="dashboard_mode",
        )
    return mode


def _render_offline_sidebar(player_ids: list[str]) -> tuple[str, bool]:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-eyebrow">Controls</div>
                <div class="sidebar-copy">
                    Select a player from the real dataset, then run the saved focus model to generate a
                    decision-ready analysis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_player = st.selectbox("Player", options=player_ids, index=0)
        analyze_clicked = st.button("Analyze Player", type="primary", use_container_width=True)
        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-eyebrow">Status thresholds</div>
                <div class="sidebar-copy">
                    Focused: 60%+ predicted focused samples<br/>
                    Moderate: 45%-59%<br/>
                    Not Focused: below 45%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected_player, analyze_clicked


def _render_realtime_sidebar() -> None:
    # UI cleanup: the previous "IMU Tools" sidebar card was removed per
    # request. The function is kept so the existing call site in
    # render_imu_mode() does not need to change.
    return


def _imu_process_is_running() -> bool:
    process = st.session_state.get(IMU_PROCESS_STATE_KEY)
    if process is None:
        return False
    return process.poll() is None


def _imu_command_line(*, serial_port: str, demo: bool) -> list[str]:
    """Build the exact subprocess command for the IMU visualizer.

    Centralised so the UI preview and the actual ``Popen`` call cannot
    drift apart.
    """

    cmd = [
        sys.executable,
        str(IMU_VISUALIZER_SCRIPT),
        "--serial", serial_port,
        "--fps", "60",
        "--alpha", "0.98",
        "--gyro-units", "auto",
        "--invert-yaw",
    ]
    if demo:
        cmd.append("--demo")
    return cmd


def _launch_imu_visualizer(cmd: list[str]) -> tuple[bool, str]:
    """Start the standalone IMU visualizer as a detached subprocess.

    Captures stdout/stderr to files under ``training_recordings/`` so the
    user can see why a launch failed instead of getting a misleading
    "running" message based only on the PID.

    Returns ``(success, message)``.
    """

    if not IMU_VISUALIZER_SCRIPT.exists():
        return False, f"Could not find {IMU_VISUALIZER_SCRIPT.name} next to the dashboard."

    if _imu_process_is_running():
        return False, "IMU visualizer is already running. Stop it before relaunching."

    try:
        IMU_STDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
        # Use "w" (not "a") so each launch produces a clean log for that run.
        stdout_fh = open(IMU_STDOUT_LOG, "w")
        stderr_fh = open(IMU_STDERR_LOG, "w")
    except Exception as exc:  # pragma: no cover - runtime path
        return False, f"Failed to open IMU log files: {type(exc).__name__}: {exc}"

    try:
        process = subprocess.Popen(
            cmd,
            cwd=str(_PROJECT_ROOT),
            stdout=stdout_fh,
            stderr=stderr_fh,
            stdin=subprocess.DEVNULL,
        )
    except Exception as exc:  # pragma: no cover - runtime path
        try:
            stdout_fh.close()
            stderr_fh.close()
        except Exception:
            pass
        return False, f"Failed to launch IMU visualizer: {type(exc).__name__}: {exc}"

    st.session_state[IMU_PROCESS_STATE_KEY] = process

    # Brief probe: if the script blew up on import / argparse / Qt init,
    # process.poll() will be non-None within ~1.5s and we can surface the
    # error to the user instead of saying "launched" based only on the PID.
    time.sleep(IMU_STARTUP_PROBE_SECONDS)
    rc = process.poll()
    if rc is not None:
        return False, (
            f"IMU visualizer failed to start (exit code {rc}). "
            f"See {IMU_STDERR_LOG} for details."
        )

    return True, f"IMU visualizer is running (PID {process.pid})."


def _stop_imu_visualizer() -> tuple[bool, str]:
    """Terminate the current IMU visualizer subprocess, if any.

    Sends ``SIGTERM`` first and falls back to ``SIGKILL`` after a short
    wait if the process does not exit cleanly.
    """

    process = st.session_state.get(IMU_PROCESS_STATE_KEY)
    if process is None:
        return False, "No IMU visualizer has been launched yet."
    if process.poll() is not None:
        return False, "IMU visualizer is already stopped."

    pid = process.pid
    try:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
    except Exception as exc:  # pragma: no cover - runtime path
        return False, f"Failed to stop IMU visualizer: {type(exc).__name__}: {exc}"

    return True, f"Stopped IMU visualizer (PID {pid})."


def _tail_log(path: Path, n: int = 30) -> str:
    """Return the last ``n`` lines of ``path`` (best-effort, no exceptions)."""

    if not path.exists():
        return ""
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.readlines()
    except Exception:
        return ""
    return "".join(lines[-n:])


def render_realtime_focus_mode() -> None:
    """Delegate to the reusable real-time focus page.

    Kept for internal fallback; not exposed in the main navigation since the
    Calibration & Live Test mode now covers the user-facing live workflow.
    Other code (e.g. ``streamlit_focus_app.py``) still imports
    :func:`render_realtime_focus_page`, so we keep this thin wrapper alive.
    """

    render_realtime_focus_page(
        imu_script_path=IMU_VISUALIZER_SCRIPT,
        imu_state_key=IMU_PROCESS_STATE_KEY,
    )


def render_calibration_mode() -> None:
    """Delegate to the reusable calibration page."""

    render_calibration_page()


def render_imu_mode() -> None:
    _render_realtime_sidebar()

    st.markdown(
        """
        <div class="layout-section">
            <div class="section-title">IMU Visualizer</div>
            <div class="section-caption">
                Open the live 3D head orientation viewer.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_top_gap(20)

    st.markdown('<div class="layout-section">', unsafe_allow_html=True)

    serial_port = st.text_input(
        "Serial port",
        value=IMU_DEFAULT_SERIAL_PORT,
        key="imu_serial_input",
    ).strip() or IMU_DEFAULT_SERIAL_PORT
    demo_mode = st.checkbox(
        "Demo mode (no hardware required)",
        value=False,
        key="imu_demo_mode",
    )

    cmd = _imu_command_line(serial_port=serial_port, demo=demo_mode)
    is_running = _imu_process_is_running()

    button_cols = st.columns(2)
    launch_clicked = button_cols[0].button(
        "Launch IMU Visualizer",
        type="primary",
        use_container_width=True,
        disabled=is_running,
        key="launch_imu_btn",
    )
    stop_clicked = button_cols[1].button(
        "Stop IMU Visualizer",
        use_container_width=True,
        disabled=not is_running,
        key="stop_imu_btn",
    )

    if launch_clicked:
        success, message = _launch_imu_visualizer(cmd)
        if success:
            st.success(message)
        else:
            st.error(message)
            stderr_tail = _tail_log(IMU_STDERR_LOG)
            if stderr_tail.strip():
                st.markdown("**stderr tail**")
                st.code(stderr_tail, language="text")
        is_running = _imu_process_is_running()

    if stop_clicked:
        ok, msg = _stop_imu_visualizer()
        if ok:
            st.success(msg)
        else:
            st.warning(msg)
        is_running = _imu_process_is_running()

    # Status block
    process = st.session_state.get(IMU_PROCESS_STATE_KEY)
    if is_running and process is not None:
        st.info(f"Status: Running · PID {process.pid}")
    elif process is not None:
        rc = process.returncode
        if rc == 0 or rc is None:
            st.caption("Status: Stopped")
        elif rc < 0:
            st.warning(f"Status: Stopped (signal {-rc})")
        else:
            st.error(f"Status: Failed (exit code {rc})")
            stderr_tail = _tail_log(IMU_STDERR_LOG)
            if stderr_tail.strip():
                st.markdown("**stderr tail**")
                st.code(stderr_tail, language="text")
    else:
        st.caption("Status: Stopped")

    with st.expander("Launch command", expanded=False):
        st.code(" ".join(shlex.quote(c) for c in cmd), language="bash")
        st.caption(f"stdout log: `{IMU_STDOUT_LOG}`")
        st.caption(f"stderr log: `{IMU_STDERR_LOG}`")

    st.markdown("</div>", unsafe_allow_html=True)


def render_offline_mode() -> None:
    model_context = get_model_context()
    st.markdown('<div class="first-screen">', unsafe_allow_html=True)
    render_overview_header(model_context)

    try:
        artifact = get_model_artifact()
        focus_df = get_focus_dataframe()
    except Exception as exc:  # pragma: no cover - dashboard runtime path
        st.error(f"Failed to load model or dataset: {exc}")
        st.stop()

    player_ids = get_available_players(focus_df)
    if not player_ids:
        st.error("No players were found in the processed EEG dataset.")
        st.stop()

    selected_player, analyze_clicked = _render_offline_sidebar(player_ids)

    preferred_model = model_context.get("Focus", {}).get("preferred_deployment_model", "XGBoost")

    render_top_gap(28)
    top_left, top_right = st.columns(2, gap="large")
    with top_left:
        render_control_panel(selected_player, preferred_model)
    with top_right:
        render_logic_panel()

    if analyze_clicked:
        st.session_state["analysis"] = analyze_player(
            player_id=selected_player,
            df=focus_df,
            artifact=artifact,
        )
        st.session_state["selected_player"] = selected_player

    if "analysis" not in st.session_state:
        render_empty_state()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    analysis = st.session_state["analysis"]

    render_top_gap(30)
    metric_cols = st.columns(5, gap="medium")
    with metric_cols[0]:
        render_metric_card("Player ID", analysis.player_id, f"{analysis.n_sessions} session(s)")
    with metric_cols[1]:
        render_metric_card("Samples", f"{analysis.n_samples:,}", "EEG windows analyzed")
    with metric_cols[2]:
        accuracy_text = f"{analysis.accuracy:.1%}" if analysis.accuracy is not None else "N/A"
        render_metric_card("Accuracy", accuracy_text, "Compared against thresholded focus labels")
    with metric_cols[3]:
        render_metric_card("Focus Ratio", f"{analysis.focus_ratio:.1%}", "Predicted focused samples")
    with metric_cols[4]:
        confidence_text = (
            f"{analysis.mean_confidence:.1%}" if analysis.mean_confidence is not None else "N/A"
        )
        render_metric_card("Mean Confidence", confidence_text, "Average confidence of predictions")
    st.markdown("</div>", unsafe_allow_html=True)

    render_row_gap()
    status_col, ratio_col = st.columns(2, gap="large")
    with status_col:
        st.markdown('<div class="layout-section status-grid-card">', unsafe_allow_html=True)
        render_status_panel(analysis.final_status, analysis.readiness_label, analysis.focus_ratio)
        st.markdown("</div>", unsafe_allow_html=True)
    with ratio_col:
        st.markdown('<div class="layout-section status-grid-card">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-label">Focus ratio</div>
                <div class="insight-value">{analysis.focus_ratio:.1%}</div>
                <div class="insight-copy">
                    A higher ratio means more of this player's EEG samples were classified as focused
                    by the saved deployment model.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(int(round(analysis.focus_ratio * 100)))
        count_cols = st.columns(2, gap="medium")
        with count_cols[0]:
            render_metric_card("Focused", f"{analysis.focused_count:,}", "Predicted focused samples")
        with count_cols[1]:
            render_metric_card("Not Focused", f"{analysis.not_focused_count:,}", "Predicted not-focused samples")
        st.markdown("</div>", unsafe_allow_html=True)

    render_row_gap()
    charts_left, charts_right = st.columns(2, gap="large")
    with charts_left:
        st.markdown('<div class="layout-section">', unsafe_allow_html=True)
        render_section_header(
            "Prediction Breakdown",
            "Distribution of focused vs not-focused predictions for the selected player.",
        )
        st.altair_chart(_build_counts_chart(analysis.prediction_counts), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with charts_right:
        st.markdown('<div class="layout-section">', unsafe_allow_html=True)
        render_section_header(
            "Prediction Trace",
            "Sample-by-sample view of the model output across the player's EEG windows.",
        )
        st.altair_chart(_build_trace_chart(analysis.prediction_trace), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    render_row_gap()
    coach_col, table_col = st.columns(2, gap="large")
    with coach_col:
        st.markdown('<div class="layout-section">', unsafe_allow_html=True)
        render_recommendations(analysis.recommendations)
        st.markdown("</div>", unsafe_allow_html=True)

    with table_col:
        st.markdown('<div class="layout-section">', unsafe_allow_html=True)
        render_section_header(
            "Session-Level Breakdown",
            "Performance summary by session for the selected player.",
        )
        st.dataframe(
            analysis.session_breakdown.style.format(
                {
                    "focus_ratio": "{:.1%}",
                    "mean_focus_probability": "{:.3f}",
                    "mean_confidence": "{:.3f}",
                    "accuracy": "{:.1%}",
                },
                na_rep="N/A",
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    render_row_gap()
    footer_left, footer_right = st.columns(2, gap="large")
    with footer_left:
        st.markdown(
            """
            <div class="layout-section">
                <div class="section-title">Decision Context</div>
                <div class="section-caption">
                    This dashboard translates EEG focus classification into a practical coaching signal.
                    It is intended for performance monitoring and should not be interpreted as a medical diagnosis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with footer_right:
        mean_prob_text = (
            f"{analysis.mean_focus_probability:.3f}"
            if analysis.mean_focus_probability is not None
            else "N/A"
        )
        st.markdown(
            f"""
            <div class="layout-section">
                <div class="section-title">Model Signal Summary</div>
                <div class="section-caption">
                    Mean predicted focus probability: <strong>{mean_prob_text}</strong><br/>
                    Status thresholds are applied on the focused prediction ratio, preserving the current ML logic.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_styles()
    st.markdown('<div class="app-shell">', unsafe_allow_html=True)

    mode = _render_mode_selector()

    if mode == "Calibration & Live Test":
        render_calibration_mode()
    elif mode == "IMU Visualizer":
        render_imu_mode()
    else:
        render_offline_mode()

    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
