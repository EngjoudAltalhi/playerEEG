"""Backup standalone Streamlit entry for the real-time focus pipeline.

The supported entry point for everyday use is the main dashboard,
which now hosts the same real-time focus UI under the
*Real-Time Focus Analysis* mode::

    streamlit run app.py

This file is kept only as a thin backup so the real-time tooling can
still be launched independently if ``app.py`` is unavailable.  It
delegates to :mod:`realtime_focus_ui` so there is **no duplicated UI
code**: both entry points render exactly the same controls and
behavior.

Run only if you really need the standalone view::

    streamlit run streamlit_focus_app.py
"""

from __future__ import annotations

import streamlit as st

from src.dashboard.realtime_focus_ui import render_realtime_focus_page


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Focus Analysis (backup)",
        page_icon=":brain:",
        layout="wide",
    )
    st.title("Real-Time Focus Analysis")
    st.caption(
        "Backup entry point. The supported launcher is "
        "`streamlit run app.py` (Real-Time Focus Analysis mode)."
    )
    render_realtime_focus_page()


if __name__ == "__main__":
    main()
