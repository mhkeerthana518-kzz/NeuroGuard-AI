"""
NeuroGuard AI - Main Application
================================
Main Streamlit application controller.
Handles session state, navigation and global styling.

Run using:
    streamlit run app.py
"""

import sys
from pathlib import Path

# ---------------- PROJECT PATH ----------------

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------- STREAMLIT CONFIGURATION ----------------

import streamlit as st
import config

st.set_page_config(
    page_title=f"{config.PROJECT_NAME} | NeuroGuard AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- GLOBAL THEME ----------------

from utils.theme import inject_custom_theme

inject_custom_theme()


# ---------------- SESSION INITIALIZATION ----------------

from utils.helpers import create_default_sample_datasets, load_metrics
from backend.data_loader import load_recording


if "initialized" not in st.session_state:

    st.session_state["current_recording"] = None
    st.session_state["metrics"] = None

    # Create sample datasets
    try:
        create_default_sample_datasets()
    except Exception as error:
        st.warning(f"Sample dataset initialization issue: {error}")

    # Load default sample recording
    default_sample = (
        config.SAMPLE_DATA_DIR / "sample_preictal_recording.csv"
    )

    if default_sample.exists():
        try:
            st.session_state["current_recording"] = load_recording(
                str(default_sample)
            )
        except Exception as error:
            st.warning(f"Could not load the sample recording: {error}")

    # Load previously saved model metrics
    try:
        metrics = load_metrics()
        st.session_state["metrics"] = metrics
    except Exception as error:
        st.warning(f"Could not load saved model metrics: {error}")

    st.session_state["initialized"] = True


# ---------------- PAGE IMPORTS ----------------

from pages import (
    dashboard,
    eeg_monitoring,
    ecg_monitoring,
    dataset_upload,
    prediction_results,
    model_comparison,
    about
)


# ---------------- SIDEBAR BRANDING ----------------

st.sidebar.markdown(
    """
    <div style="padding: 12px 0 8px 0;">
        <div style="
            font-size: 25px;
            font-weight: 700;
            color: #E8EDF3;
        ">
            🧠 NeuroGuard AI
        </div>
        <div style="
            font-size: 12px;
            color: #78B7AE;
            margin-top: 5px;
        ">
            EEG + ECG Research Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()


# ---------------- NAVIGATION ----------------

PAGES = {
    "📊 Dashboard": dashboard,
    "⚡ EEG Monitoring": eeg_monitoring,
    "❤️ ECG Monitoring": ecg_monitoring,
    "📁 Dataset Upload": dataset_upload,
    "🎯 Prediction Results": prediction_results,
    "🔬 Model Comparison": model_comparison,
    "📖 About Project": about
}

selected_page_name = st.sidebar.radio(
    "NAVIGATION",
    list(PAGES.keys()),
    index=0
)


# ---------------- SESSION TELEMETRY ----------------

st.sidebar.divider()

st.sidebar.markdown("### Session Overview")

rec = st.session_state.get("current_recording")

if rec is not None:

    if getattr(rec, "is_simulated", False):
        st.sidebar.info("Demo synthetic recording")
    else:
        st.sidebar.success("User recording loaded")

    st.sidebar.caption(
        f"Duration: {rec.duration_sec:.1f} seconds"
    )

    st.sidebar.caption(
        f"EEG channels: {len(rec.eeg_signals)}"
    )

    st.sidebar.caption(
        f"ECG channel: {'Available' if rec.has_ecg else 'Not available'}"
    )

else:
    st.sidebar.info("No recording loaded")


# ---------------- MODEL STATUS ----------------

st.sidebar.divider()

eeg_ready = config.EEG_MODEL_PATH.exists()
multi_ready = config.MULTIMODAL_MODEL_PATH.exists()

st.sidebar.markdown("### Model Status")

st.sidebar.caption(
    f"EEG-only: {'Ready' if eeg_ready else 'Not trained'}"
)

st.sidebar.caption(
    f"EEG + ECG: {'Ready' if multi_ready else 'Not trained'}"
)


# ---------------- FOOTER ----------------

st.sidebar.divider()

st.sidebar.caption(
    f"NeuroGuard AI | Version {config.VERSION}"
)

st.sidebar.caption(
    "Academic Research Prototype"
)


# ---------------- PAGE RENDERING ----------------

selected_module = PAGES[selected_page_name]

selected_module.render()