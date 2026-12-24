"""
NeuroGuard AI - EEG Monitoring
==============================
EEG signal visualisation, filtering and spectral analysis.
Elegant dark research interface.
"""

import streamlit as st
import numpy as np
import pandas as pd

from scipy import signal

import config

from backend.data_loader import load_recording, RecordingData
from backend.preprocessing import Preprocessor

from utils.visualization import (
    plot_eeg_signals,
    plot_power_spectrum
)

from utils.helpers import generate_synthetic_eeg_ecg
from utils.theme import inject_custom_theme


def render():

    inject_custom_theme()

    # ---------------- PAGE HEADER ----------------

    st.title("EEG Monitoring")

    st.caption(
        "Explore EEG waveforms, signal characteristics, "
        "digital filtering and frequency distribution."
    )

    st.divider()

    preprocessor = Preprocessor()

    # ---------------- SIGNAL SOURCE ----------------

    st.sidebar.subheader("EEG Signal Source")

    source_type = st.sidebar.radio(
        "Choose Signal Source",
        [
            "Active Session Recording",
            "Select Sample Dataset",
            "Simulated Physiological Demo",
            "Upload EEG (EDF/CSV)"
        ]
    )

    recording: RecordingData = None

    # Active session
    if source_type == "Active Session Recording":

        recording = st.session_state.get(
            "current_recording"
        )

        if recording is None:

            st.info(
                "No active recording found. "
                "Trying the default sample recording."
            )

            sample_path = (
                config.SAMPLE_DATA_DIR
                / "sample_preictal_recording.csv"
            )

            if sample_path.exists():

                try:
                    recording = load_recording(
                        str(sample_path)
                    )

                    st.session_state["current_recording"] = recording

                except Exception as error:
                    st.error(f"Could not load recording: {error}")

    # Sample dataset
    elif source_type == "Select Sample Dataset":

        sample_choice = st.sidebar.selectbox(
            "Select Sample File",
            [
                "sample_preictal_recording.csv",
                "sample_interictal_recording.csv"
            ]
        )

        sample_path = (
            config.SAMPLE_DATA_DIR / sample_choice
        )

        if sample_path.exists():

            try:
                recording = load_recording(
                    str(sample_path)
                )

                st.session_state["current_recording"] = recording

            except Exception as error:
                st.error(f"Could not load sample: {error}")

        else:
            st.sidebar.warning("Sample file not found.")

    # Simulated demo
    elif source_type == "Simulated Physiological Demo":

        state_mode = st.sidebar.selectbox(
            "Demonstration State",
            ["preictal", "interictal"]
        )

        try:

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

        except Exception as error:
            st.error(f"Demo generation failed: {error}")

    # Upload recording
    elif source_type == "Upload EEG (EDF/CSV)":

        uploaded = st.sidebar.file_uploader(
            "Upload EEG Recording",
            type=["edf", "csv"]
        )

        if uploaded:

            try:

                temp_path = (
                    config.RAW_DATA_DIR / uploaded.name
                )

                with open(temp_path, "wb") as file:
                    file.write(uploaded.getbuffer())

                recording = load_recording(
                    str(temp_path)
                )

                st.session_state["current_recording"] = recording

                st.sidebar.success("Recording loaded.")

            except Exception as error:
                st.sidebar.error(
                    f"Unable to read recording: {error}"
                )

    # ---------------- VALIDATE RECORDING ----------------

    if recording is None or not recording.has_eeg:

        st.warning(
            "No EEG data is available. "
            "Select a sample, load an active recording "
            "or upload a supported file."
        )

        return

    if recording.is_simulated:

        st.info(
            "**Synthetic demonstration data:** "
            "These signals are generated for academic "
            "development and visualisation. They are not "
            "real patient recordings."
        )

    # ---------------- SIGNAL OVERVIEW ----------------

    st.subheader("Signal Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Sampling Rate",
        f"{recording.fs_eeg:.1f} Hz"
    )

    c2.metric(
        "Duration",
        f"{recording.duration_sec:.1f} sec"
    )

    c3.metric(
        "EEG Channels",
        len(recording.eeg_signals)
    )

    c4.metric(
        "Data Points",
        f"{len(recording.time):,}"
    )

    st.divider()

    # ---------------- FILTER CONTROLS ----------------

    st.subheader("Signal Processing")

    st.caption(
        "Configure digital filters and choose the "
        "signal window for visualisation."
    )

    f1, f2 = st.columns(2)

    with f1:

        apply_filter = st.checkbox(
            "Enable EEG Bandpass Filter",
            value=True
        )

        apply_notch = st.checkbox(
            "Enable Powerline Notch Filter",
            value=True
        )

    with f2:

        max_duration = max(
            1,
            min(60, int(recording.duration_sec))
        )

        default_duration = min(
            10,
            max_duration
        )

        display_duration = st.slider(
            "Display Window (seconds)",
            min_value=1,
            max_value=max_duration,
            value=default_duration,
            step=1
        )

        channel_to_inspect = st.selectbox(
            "Select Channel for Detailed Analysis",
            list(recording.eeg_signals.keys())
        )

    # ---------------- PROCESS EEG SIGNALS ----------------

    processed_eeg = {}

    for channel, raw_signal in recording.eeg_signals.items():

        arr = np.asarray(
            raw_signal,
            dtype=float
        ).copy()

        if apply_filter:

            arr = preprocessor.apply_bandpass(
                arr,
                recording.fs_eeg,
                config.EEG_BANDPASS_LOW,
                config.EEG_BANDPASS_HIGH
            )

        if apply_notch:

            arr = preprocessor.apply_notch(
                arr,
                recording.fs_eeg,
                config.NOTCH_FREQ
            )

        processed_eeg[channel] = arr

    # ---------------- EEG WAVEFORM ----------------

    st.divider()

    st.subheader("EEG Waveform Visualisation")

    filter_status = (
        "Filtered"
        if apply_filter or apply_notch
        else "Raw"
    )

    st.caption(
        f"Displaying {filter_status} EEG signals "
        f"for the first {display_duration} seconds."
    )

    fig_eeg = plot_eeg_signals(
        recording.time,
        processed_eeg,
        title="Multi-Channel EEG Signals",
        max_duration_sec=display_duration
    )

    st.pyplot(
        fig_eeg,
        use_container_width=True
    )

    st.divider()

    # ---------------- CHANNEL ANALYSIS ----------------

    st.subheader(
        f"Detailed Channel Analysis: {channel_to_inspect}"
    )

    ch_signal = processed_eeg[channel_to_inspect]

    if len(ch_signal) == 0:

        st.warning("Selected channel contains no data.")
        return

    s1, s2 = st.columns([1, 2])

    with s1:

        st.markdown("#### Signal Statistics")

        stats_df = pd.DataFrame({
            "Metric": [
                "Mean",
                "Standard Deviation",
                "Variance",
                "Minimum",
                "Maximum",
                "Peak-to-Peak",
                "RMS"
            ],

            "Value": [
                f"{np.mean(ch_signal):.3f}",
                f"{np.std(ch_signal):.3f}",
                f"{np.var(ch_signal):.3f}",
                f"{np.min(ch_signal):.3f}",
                f"{np.max(ch_signal):.3f}",
                f"{np.ptp(ch_signal):.3f}",
                f"{np.sqrt(np.mean(ch_signal ** 2)):.3f}"
            ]
        })

        st.dataframe(
            stats_df,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Values are in the signal's stored units."
        )

    # ---------------- POWER SPECTRAL DENSITY ----------------

    with s2:

        st.markdown("#### Power Spectral Density")

        try:

            if len(ch_signal) < 2:
                st.warning(
                    "Not enough samples for spectral analysis."
                )

            else:

                nperseg = min(
                    len(ch_signal),
                    max(
                        2,
                        int(recording.fs_eeg * 2.0)
                    )
                )

                freqs, psd = signal.welch(
                    ch_signal,
                    fs=recording.fs_eeg,
                    nperseg=nperseg
                )

                fig_psd = plot_power_spectrum(
                    freqs,
                    psd,
                    title=f"PSD - {channel_to_inspect}"
                )

                st.pyplot(
                    fig_psd,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Unable to calculate power spectrum: {error}"
            )

    # ---------------- FOOTER ----------------

    st.divider()

    st.caption(
        "NeuroGuard AI | EEG Signal Analysis | "
        "Academic Research Prototype"
    )


if __name__ == "__main__":
    render()