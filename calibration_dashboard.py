"""Backup standalone Streamlit entry for the calibration workflow.

The supported launcher is the main dashboard, which now hosts the
calibration UI under the **Calibration** sidebar mode::

    streamlit run app.py

This file is kept only as a thin backup so the calibration workflow
can still be launched independently if ``app.py`` is unavailable.
It delegates to :func:`calibration_ui.render_calibration_page`, so
there is **no duplicated UI code**: both entry points render exactly
the same controls and behavior.

Run only if you really need the standalone view::

    streamlit run calibration_dashboard.py
"""

from __future__ import annotations

import streamlit as st

from src.dashboard.calibration_ui import render_calibration_page


def main() -> None:
    st.set_page_config(
        page_title="EEG Focus Calibration (backup)",
        page_icon=":brain:",
        layout="wide",
    )
    st.title("EEG Focus Calibration")
    st.caption(
        "Backup entry point. The supported launcher is "
        "`streamlit run app.py` (Calibration mode)."
    )
    render_calibration_page()


if __name__ == "__main__":
    main()
