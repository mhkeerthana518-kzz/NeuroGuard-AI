"""
NeuroGuard AI - ECG Monitoring
ECG waveform, R-peak detection and exploratory HRV analysis.
Academic demonstration only — not a clinical monitoring tool.
"""

import streamlit as st
import numpy as np
import pandas as pd

import config
from backend.data_loader import load_recording, RecordingData
from backend.preprocessing import Preprocessor
from backend.feature_extraction import detect_r_peaks
from utils.visualization import plot_ecg_signal
from utils.helpers import generate_synthetic_eeg_ecg
from utils.theme import inject_custom_theme


def calculate_hrv(r_peaks, fs):
    """Calculate basic exploratory HRV metrics from detected R-peaks."""

    if len(r_peaks) < 3:
        return None

    rr_sec = np.diff(r_peaks) / fs

    # Remove implausible intervals and obvious detection outliers.
    valid = rr_sec[(rr_sec > 0) & (rr_sec < 3)]

    if len(valid) < 2:
        return None

    median_rr = np.median(valid)
    valid = valid[
        (valid >= median_rr * 0.5) &
        (valid <= median_rr * 1.5)
    ]

    if len(valid) < 2:
        return None

    rr_ms = valid * 1000
    heart_rate = 60 / np.mean(valid)
    sdnn = np.std(rr_ms, ddof=1)
    differences = np.diff(rr_ms)
    rmssd = np.sqrt(np.mean(differences ** 2))
    pnn50 = np.mean(np.abs(differences) > 50) * 100

    return {
        "heart_rate": heart_rate,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "pnn50": pnn50,
        "rr_ms": rr_ms
    }


def render():
    inject_custom_theme()

    st.title("ECG Monitoring")
    st.caption(
        "Explore ECG waveforms, detected R-peaks and basic "
        "heart-rate variability measurements."
    )

    preprocessor = Preprocessor()

    # ---------------- DATA SOURCE ----------------

    st.sidebar.subheader("ECG Signal Source")

    source_type = st.sidebar.radio(
        "Choose signal source:",
        [
            "Active Session Recording",
            "Select Sample Dataset",
            "Simulated Physiological Demo",
            "Upload ECG (EDF/CSV)"
        ]
    )

    recording = None

    if source_type == "Active Session Recording":
        recording = st.session_state.get("current_recording")

        if recording is None:
            sample_path = (
                config.SAMPLE_DATA_DIR /
                "sample_preictal_recording.csv"
            )

            if sample_path.exists():
                recording = load_recording(str(sample_path))
                st.session_state["current_recording"] = recording

    elif source_type == "Select Sample Dataset":
        sample_choice = st.sidebar.selectbox(
            "Sample file:",
            [
                "sample_preictal_recording.csv",
                "sample_interictal_recording.csv"
            ]
        )

        sample_path = config.SAMPLE_DATA_DIR / sample_choice

        if sample_path.exists():
            recording = load_recording(str(sample_path))
            st.session_state["current_recording"] = recording

    elif source_type == "Simulated Physiological Demo":
        state_mode = st.sidebar.selectbox(
            "Demonstration state:",
            ["preictal", "interictal"]
        )

        df_sim, meta = generate_synthetic_eeg_ecg(
            duration_sec=60.0,
            fs=256.0,
            state=state_mode
        )

        eeg_dict = {
            col: df_sim[col].values
            for col in meta["eeg_channels"]
        }

        recording = RecordingData(
            time=df_sim["time_sec"].values,
            eeg_signals=eeg_dict,
            ecg_signal=df_sim["ECG"].values,
            fs_eeg=256.0,
            fs_ecg=256.0,
            duration_sec=60.0,
            channel_names=meta["channels"],
            is_simulated=True
        )

    elif source_type == "Upload ECG (EDF/CSV)":
        uploaded = st.sidebar.file_uploader(
            "Upload recording",
            type=["edf", "csv"]
        )

        if uploaded:
            try:
                config.RAW_DATA_DIR.mkdir(
                    parents=True,
                    exist_ok=True
                )

                temp_path = config.RAW_DATA_DIR / uploaded.name

                with open(temp_path, "wb") as file:
                    file.write(uploaded.getbuffer())

                recording = load_recording(str(temp_path))
                st.session_state["current_recording"] = recording

                st.sidebar.success("Recording loaded.")

            except Exception as error:
                st.sidebar.error(f"Could not load file: {error}")

    # ---------------- VALIDATE RECORDING ----------------

    if recording is None or not recording.has_ecg:
        st.warning("No ECG signal is available in this recording.")
        st.info(
            "Choose a sample dataset or the simulated demonstration "
            "from the sidebar to explore this page."
        )
        return

    if recording.is_simulated:
        st.info(
            "**Simulated demonstration:** These are generated signals, "
            "not real patient recordings or clinical measurements."
        )

    fs = recording.fs_ecg or 256.0

    if fs <= 0:
        st.error("The ECG sampling frequency is invalid.")
        return

    # ---------------- PREPROCESSING ----------------

    try:
        raw_ecg = np.asarray(recording.ecg_signal, dtype=float)
        filtered_ecg = preprocessor.preprocess_ecg_signal(
            raw_ecg,
            fs
        )

        r_peaks = np.asarray(
            detect_r_peaks(filtered_ecg, fs),
            dtype=int
        )

        r_peaks = r_peaks[
            (r_peaks >= 0) &
            (r_peaks < len(filtered_ecg))
        ]

    except Exception as error:
        st.error(f"ECG processing failed: {error}")
        return

    hrv = calculate_hrv(r_peaks, fs)

    # ---------------- OVERVIEW ----------------

    st.subheader("Signal Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Sampling Frequency",
        f"{fs:.0f} Hz"
    )

    col2.metric(
        "Detected R-peaks",
        f"{len(r_peaks)}"
    )

    col3.metric(
        "Recording Duration",
        f"{recording.duration_sec:.1f} sec"
    )

    st.divider()

    # ---------------- ECG DISPLAY CONTROLS ----------------

    st.subheader("ECG Waveform")

    col1, col2 = st.columns(2)

    with col1:
        show_filtered = st.checkbox(
            "Show filtered ECG",
            value=True
        )

    with col2:
        show_peaks = st.checkbox(
            "Highlight detected R-peaks",
            value=True
        )

    max_duration = max(
        2.0,
        min(60.0, float(recording.duration_sec))
    )

    default_duration = min(10.0, max_duration)

    display_sec = st.slider(
        "Display duration (seconds)",
        min_value=2.0,
        max_value=max_duration,
        value=default_duration,
        step=1.0
    )

    display_signal = (
        filtered_ecg if show_filtered else raw_ecg
    )

    peaks_to_plot = r_peaks if show_peaks else None

    try:
        fig_ecg = plot_ecg_signal(
            recording.time,
            display_signal,
            r_peaks=peaks_to_plot,
            title="ECG Signal with Detected R-peaks",
            max_duration_sec=display_sec
        )

        st.pyplot(fig_ecg, use_container_width=True)

    except Exception as error:
        st.error(f"Could not display ECG waveform: {error}")

    st.divider()

    # ---------------- HEART RATE AND HRV ----------------

    st.subheader("Heart Rate and HRV Analysis")

    if hrv is None:
        st.warning(
            "Not enough reliable R-peak intervals were detected "
            "to calculate the displayed HRV measurements."
        )

        st.caption(
            "Try a longer recording or check the signal quality. "
            "Unavailable measurements are not replaced with assumed values."
        )

    else:
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Mean Heart Rate",
            f"{hrv['heart_rate']:.1f} BPM"
        )

        col2.metric(
            "SDNN",
            f"{hrv['sdnn']:.1f} ms"
        )

        col3.metric(
            "RMSSD",
            f"{hrv['rmssd']:.1f} ms"
        )

        col4.metric(
            "pNN50",
            f"{hrv['pnn50']:.1f}%"
        )

        st.caption(
            "These are exploratory calculations from detected beat "
            "intervals. Short recordings and imperfect peak detection "
            "can affect their reliability."
        )

        # ---------------- HRV TABLE ----------------

        st.markdown("#### Measurement Details")

        hrv_df = pd.DataFrame([
            {
                "Measurement": "Mean Heart Rate",
                "Value": f"{hrv['heart_rate']:.2f} BPM"
            },
            {
                "Measurement": "SDNN",
                "Value": f"{hrv['sdnn']:.2f} ms"
            },
            {
                "Measurement": "RMSSD",
                "Value": f"{hrv['rmssd']:.2f} ms"
            },
            {
                "Measurement": "pNN50",
                "Value": f"{hrv['pnn50']:.2f}%"
            }
        ])

        st.dataframe(
            hrv_df,
            hide_index=True,
            use_container_width=True
        )

        # ---------------- RR INTERVAL CHART ----------------

        st.markdown("#### RR Interval Trend")

        if len(hrv["rr_ms"]) >= 2:
            rr_chart = pd.DataFrame({
                "RR Interval (ms)": hrv["rr_ms"]
            })

            st.line_chart(
                rr_chart,
                use_container_width=True
            )
        else:
            st.info("Not enough intervals to display a trend.")

    st.divider()

    st.caption(
        "NeuroGuard AI is an academic prototype. "
        "ECG and HRV measurements on this page are not intended "
        "for medical diagnosis or clinical decisions."
    )


if __name__ == "__main__":
    render()