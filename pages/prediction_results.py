
"""
NeuroGuard AI - Prediction Results
Academic seizure-prediction prototype.
"""

import streamlit as st
import pandas as pd
import config

from backend.data_loader import load_recording
from backend.eeg_model import EEGOnlyModel
from backend.multimodal_model import MultimodalModel
from backend.prediction import PredictionEngine
from utils.visualization import plot_prediction_timeline
from utils.theme import inject_custom_theme


def render():
    inject_custom_theme()

    st.title("Prediction Results")
    st.caption("Explore model outputs and preictal risk patterns.")

    st.warning(
        f"{config.ACADEMIC_DISCLAIMER} "
        "This prototype is not a medical diagnostic or warning device."
    )

    # Load active recording
    recording = st.session_state.get("current_recording")

    if recording is None:
        sample = config.SAMPLE_DATA_DIR / "sample_preictal_recording.csv"

        if sample.exists():
            recording = load_recording(str(sample))
            st.session_state["current_recording"] = recording
        else:
            st.info("Please load a recording from Dataset Upload first.")
            return

    if recording.is_simulated:
        st.info("Demo mode: results are based on simulated signals.")

    # Load trained models
    try:
        eeg_model = (
            EEGOnlyModel.load()
            if config.EEG_MODEL_PATH.exists() else None
        )

        multi_model = (
            MultimodalModel.load()
            if config.MULTIMODAL_MODEL_PATH.exists() else None
        )

    except Exception as error:
        st.error(f"Could not load models: {error}")
        return

    if eeg_model is None or multi_model is None:
        st.warning("Train the models from the Dashboard first.")
        return

    # Prediction settings
    st.subheader("Prediction Settings")

    col1, col2 = st.columns(2)

    with col1:
        model_choice = st.selectbox(
            "Model",
            ["EEG + ECG Multimodal", "EEG-Only Baseline"]
        )

    with col2:
        threshold = st.slider(
            "Decision Threshold",
            0.10,
            0.90,
            float(config.DECISION_THRESHOLD),
            0.05
        )

    # Optional seizure annotation
    st.markdown("#### Seizure Annotation")

    has_annotation = st.checkbox(
        "I have a known seizure onset time for this recording",
        value=False
    )

    onset = None

    if has_annotation:
        onset = st.number_input(
            "Known onset time (seconds)",
            min_value=0.0,
            max_value=float(recording.duration_sec),
            value=float(recording.duration_sec * 0.5),
            step=1.0
        )

        st.caption(
            "Enter an actual onset time from the recording annotation."
        )

    # Run prediction
    if st.button(
        "Run Prediction",
        type="primary",
        use_container_width=True
    ):
        engine = PredictionEngine(
            eeg_model=eeg_model,
            multimodal_model=multi_model,
            threshold=threshold,
            persistence_windows=config.ALARM_PERSISTENCE_WINDOWS
        )

        preferred = (
            "multimodal"
            if model_choice == "EEG + ECG Multimodal"
            else "eeg_only"
        )

        with st.spinner("Processing recording..."):
            try:
                result = engine.run_prediction(
                    recording=recording,
                    preferred_model=preferred,
                    seizure_onset_sec=onset
                )

                st.session_state["last_prediction_result"] = result
                st.session_state["last_prediction_threshold"] = threshold

            except Exception as error:
                st.error(f"Prediction failed: {error}")
                return

    # Retrieve results
    result = st.session_state.get("last_prediction_result")

    if result is None:
        st.info("Run a prediction to view the results.")
        return

    if not result.is_success:
        st.error(f"Prediction failed: {result.error_message}")
        return

    scores = list(result.probabilities)

    if not scores:
        st.error("No prediction scores are available.")
        return

    latest_score = float(scores[-1])
    highest_score = float(max(scores))

    used_threshold = st.session_state.get(
        "last_prediction_threshold",
        threshold
    )

    # Main prediction result
    st.divider()
    st.subheader("NeuroGuard AI — Prediction Result")

    if latest_score >= used_threshold:
        st.error(
            "HIGHER MODEL-INDICATED RISK",
            icon="⚠️"
        )

        st.write(
            "The latest analysed window shows a stronger model "
            "response to patterns associated with preictal activity."
        )

    else:
        st.success(
            "LOWER MODEL-INDICATED RISK",
            icon="✅"
        )

        st.write(
            "The latest analysed window shows a lower model response "
            "to patterns associated with preictal activity."
        )

    st.caption(
        "This is an experimental model indication, not a confirmed "
        "seizure prediction or medical warning."
    )

    # Technical scores
    st.subheader("Model Score Details")

    c1, c2 = st.columns(2)

    c1.metric(
        "Latest Model Score",
        f"{latest_score * 100:.1f}%"
    )

    c2.metric(
        "Highest Model Score",
        f"{highest_score * 100:.1f}%"
    )

    st.caption(
        "Scores are model outputs, not calibrated probabilities "
        "of an epileptic seizure."
    )

    # Recording and model details
    st.subheader("Analysis Details")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Model Used",
        "EEG + ECG" if result.model_mode == "multimodal" else "EEG Only"
    )

    c2.metric(
        "Windows Evaluated",
        result.total_windows
    )

    c3.metric(
        "Sustained Crossings",
        result.alarm_count
    )

    st.caption(f"Decision threshold: {used_threshold:.2f}")

    # Sustained alarm information
    if result.alarm_count > 0:
        st.warning(
            f"{result.alarm_count} sustained window(s) crossed "
            "the decision threshold."
        )
    else:
        st.info("No sustained threshold crossing occurred.")

    # Lead time
    if onset is not None:
        if result.lead_time_min is not None and result.lead_time_min > 0:
            st.metric(
                "Calculated Lead Time",
                f"{result.lead_time_min:.2f} minutes"
            )
        else:
            st.info(
                "No positive prediction lead time was calculated."
            )
    else:
        st.caption(
            "Lead time is unavailable because no seizure onset "
            "annotation was supplied."
        )

    # Prediction timeline
    st.subheader("Risk Score Timeline")

    onset_min = (
        result.seizure_onset_sec / 60
        if onset is not None and result.seizure_onset_sec is not None
        else None
    )

    fig = plot_prediction_timeline(
        time_minutes=result.timestamps_min,
        probabilities=result.probabilities,
        threshold=used_threshold,
        seizure_onset_min=onset_min,
        sph_min=config.SPH_MIN,
        title="Model Output Across Recording Windows"
    )

    st.pyplot(fig, use_container_width=True)

    # Detailed results
    with st.expander("View Window-by-Window Results"):

        df = pd.DataFrame({
            "Time (seconds)": result.timestamps_sec,

            "Time (minutes)": [
                t / 60 for t in result.timestamps_sec
            ],

            "Model Score (%)": [
                p * 100 for p in scores
            ],

            "Threshold Crossed": [
                "Yes" if p == 1 else "No"
                for p in result.raw_predictions
            ],

            "Sustained Crossing": [
                "Yes" if p == 1 else "No"
                for p in result.smoothed_alarms
            ]
        })

        st.dataframe(
            df.round(2),
            hide_index=True,
            use_container_width=True
        )

    st.caption(
        "NeuroGuard AI is an academic prototype. Its outputs require "
        "validation using appropriately annotated real-world datasets."
    )


if __name__ == "__main__":
    render()
