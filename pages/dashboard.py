"""
NeuroGuard AI - Dashboard
Clean, elegant dark research dashboard.
"""

import streamlit as st
import config

from utils.helpers import load_metrics
from utils.visualization import (
    plot_model_comparison_bar,
    plot_far_comparison_bar,
)
from utils.theme import inject_custom_theme
from backend.trainer import train_and_evaluate_models


def render():
    inject_custom_theme()

    # ---------------- HEADER ----------------
    st.title("NeuroGuard AI")
    st.caption(
        f"{config.PROJECT_SUBTITLE} | Academic Research Prototype v{config.VERSION}"
    )

    st.warning(
        "Academic research prototype only. Not clinically validated and "
        "not intended for diagnosis, treatment, patient monitoring, "
        "or medical decisions."
    )

    # ---------------- SYSTEM OVERVIEW ----------------
    st.subheader("System Overview")

    current_rec = st.session_state.get("current_recording")

    has_eeg = bool(current_rec and current_rec.has_eeg)
    has_ecg = bool(current_rec and current_rec.has_ecg)

    raw_files = list(config.RAW_DATA_DIR.glob("*.*"))
    sample_files = (
        list(config.SAMPLE_DATA_DIR.glob("*.csv"))
        + list(config.SAMPLE_DATA_DIR.glob("*.edf"))
    )

    eeg_model_exists = config.EEG_MODEL_PATH.exists()
    multi_model_exists = config.MULTIMODAL_MODEL_PATH.exists()
    models_ready = eeg_model_exists and multi_model_exists

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("EEG Signal", "Available" if has_eeg else "Standby")

    with c2:
        st.metric("ECG Signal", "Available" if has_ecg else "Standby")

    with c3:
        st.metric("Stored Datasets", len(raw_files) + len(sample_files))

    with c4:
        st.metric(
            "Prediction Models",
            "Ready" if models_ready else "Not trained"
        )

    st.divider()

    # ---------------- MODEL MANAGEMENT ----------------
    st.subheader("Model Management")

    st.markdown(
        """
        NeuroGuard AI compares two machine learning approaches:

        - **EEG-only model:** Uses features extracted from brain signals.
        - **EEG + ECG model:** Combines brain and cardiac signal features.
        """
    )

    st.caption(
        "The comparison explores whether combining both signal types "
        "can improve prediction performance and reduce false alarms."
    )

    if st.button(
        "Train and Compare Models",
        type="primary",
        use_container_width=True
    ):
        try:
            with st.spinner("Training and evaluating models..."):
                metrics = train_and_evaluate_models(force_retrain=True)

            st.session_state["metrics"] = metrics
            st.success("Model training and evaluation completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Model training failed: {error}")

    st.divider()

    # ---------------- MODEL EVALUATION ----------------
    st.subheader("Model Evaluation")

    metrics = st.session_state.get("metrics")
    if metrics is None:
        metrics = load_metrics()

    if metrics:
        eeg_m = metrics.get("eeg_only", {})
        multi_m = metrics.get("multimodal", {})
        comp = metrics.get("comparison", {})

        st.info(
            "**Demonstration results:** The current training pipeline uses "
            "synthetically generated EEG and ECG signals. These results "
            "must not be interpreted as clinical performance."
        )

        def percentage(value):
            if value is None:
                return "N/A"
            try:
                return f"{float(value) * 100:.1f}%"
            except (TypeError, ValueError):
                return "N/A"

        def percentage_difference(value):
            if value is None:
                return None
            try:
                return f"{float(value) * 100:+.1f}% vs EEG-only"
            except (TypeError, ValueError):
                return None

        def far_value(value):
            if value is None:
                return "N/A"
            try:
                return f"{float(value):.2f}/hr"
            except (TypeError, ValueError):
                return "N/A"

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.metric(
                "Sensitivity",
                percentage(multi_m.get("sensitivity")),
                percentage_difference(comp.get("sensitivity_diff"))
            )

        with m2:
            st.metric(
                "Specificity",
                percentage(multi_m.get("specificity")),
                percentage_difference(comp.get("specificity_diff"))
            )

        with m3:
            st.metric(
                "Precision",
                percentage(multi_m.get("precision")),
                percentage_difference(comp.get("precision_diff"))
            )

        with m4:
            far_diff = comp.get("far_diff")
            try:
                far_delta = (
                    f"{float(far_diff):+.2f}/hr vs EEG-only"
                    if far_diff is not None else None
                )
            except (TypeError, ValueError):
                far_delta = None

            st.metric(
                "False Alarms / Hour",
                far_value(multi_m.get("far_per_hour")),
                far_delta,
                delta_color="inverse"
            )

        conclusion = comp.get("conclusion")
        if conclusion:
            st.markdown("#### Research Observation")
            st.write(conclusion)

        st.markdown("#### Model Comparison")

        chart1, chart2 = st.columns(2)

        with chart1:
            st.pyplot(
                plot_model_comparison_bar(eeg_m, multi_m),
                use_container_width=True
            )

        with chart2:
            st.pyplot(
                plot_far_comparison_bar(
                    eeg_m.get("far_per_hour", 0.0),
                    multi_m.get("far_per_hour", 0.0)
                ),
                use_container_width=True
            )

    else:
        st.info(
            "No evaluation results are available yet. "
            "Train the models to view the demonstration results."
        )

    st.divider()

    # ---------------- PROJECT WORKFLOW ----------------
    st.subheader("Project Workflow")

    w1, w2 = st.columns(2)

    with w1:
        with st.container(border=True):
            st.markdown("### 01 · Dataset Upload")
            st.write(
                "Upload and inspect EEG and ECG recordings "
                "in supported EDF or CSV formats."
            )

        with st.container(border=True):
            st.markdown("### 02 · EEG Monitoring")
            st.write(
                "Explore EEG waveforms, signal characteristics "
                "and frequency components."
            )

    with w2:
        with st.container(border=True):
            st.markdown("### 03 · ECG Monitoring")
            st.write(
                "Explore ECG waveforms, R-peaks and available "
                "cardiac signal features."
            )

        with st.container(border=True):
            st.markdown("### 04 · Prediction & Comparison")
            st.write(
                "View prototype predictions and compare "
                "EEG-only and EEG + ECG model results."
            )

    st.divider()

    st.caption(
        "NeuroGuard AI | Academic Mini Project | Research Prototype"
    )


if __name__ == "__main__":
    render()