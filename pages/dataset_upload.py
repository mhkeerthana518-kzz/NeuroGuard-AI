"""
NeuroGuard AI - Dataset Upload and Validation
Academic prototype for EEG and ECG dataset inspection.
"""

import streamlit as st
import pandas as pd
from pathlib import Path

import config
from backend.data_loader import load_recording, identify_channel_type
from utils.theme import inject_custom_theme


def show_recording_summary(rec):
    """Display recording information and detected channel types."""

    st.divider()
    st.subheader("Recording Overview")

    summary = rec.summary()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Duration",
        f"{summary['duration_sec']:.1f} sec"
    )

    col2.metric(
        "EEG Sampling Rate",
        f"{summary['fs_eeg']:.1f} Hz"
    )

    col3.metric(
        "EEG Channels",
        str(summary["eeg_channel_count"])
    )

    col4.metric(
        "ECG Available",
        "Yes" if summary["has_ecg"] else "No"
    )

    st.markdown("#### Channel Classification")

    channel_records = []

    for channel in rec.channel_names:
        channel_type = identify_channel_type(channel)

        channel_records.append({
            "Channel": channel,
            "Detected Type": channel_type.upper(),
            "Status": (
                "Recognized"
                if channel_type in ["eeg", "ecg"]
                else "Auxiliary / Unclassified"
            )
        })

    if channel_records:
        st.dataframe(
            pd.DataFrame(channel_records),
            hide_index=True,
            use_container_width=True
        )
    else:
        st.info("No channel names were returned.")

    if not rec.has_eeg:
        st.error(
            "No EEG channels detected. "
            "This recording cannot be used for EEG-based prediction."
        )
    elif not rec.has_ecg:
        st.warning(
            "No ECG channel detected. "
            "The recording may be usable for an EEG-only workflow."
        )
    else:
        st.success(
            "Both EEG and ECG channels were detected."
        )

    st.caption(
        "Channel detection is an initial inspection only. "
        "It does not confirm signal quality, correct annotations, "
        "or suitability for model training."
    )


def render():
    inject_custom_theme()

    st.title("Dataset Upload")
    st.caption(
        "Upload, inspect and validate EEG/ECG recordings "
        "for the NeuroGuard AI prototype."
    )

    tab_upload, tab_sample, tab_guide = st.tabs([
        "Upload Dataset",
        "Sample Datasets",
        "Dataset Guide"
    ])

    # ==================================================
    # TAB 1 - UPLOAD
    # ==================================================

    with tab_upload:
        st.subheader("Upload a Recording")

        st.write(
            "Select an EDF or CSV file containing physiological "
            "signals. The application will attempt to load the "
            "recording and inspect its channels."
        )

        uploaded_file = st.file_uploader(
            "Choose a dataset file",
            type=["edf", "csv"],
            help="Supported file types: EDF and CSV.",
            max_upload_size=3072
        )

        if uploaded_file is not None:

            st.info(
                f"Selected file: **{uploaded_file.name}** "
                f"({uploaded_file.size / 1024:.1f} KB)"
            )

            if st.button(
                "Upload and Validate",
                type="primary",
                use_container_width=True
            ):

                try:
                    config.RAW_DATA_DIR.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    # Use only the filename, not any supplied path.
                    safe_name = Path(uploaded_file.name).name

                    if not safe_name:
                        raise ValueError("Invalid filename.")

                    target_path = config.RAW_DATA_DIR / safe_name

                    with st.spinner(
                        "Loading and inspecting the recording..."
                    ):
                        with open(target_path, "wb") as file:
                            file.write(uploaded_file.getbuffer())

                        rec = load_recording(str(target_path))

                    if rec is None:
                        raise ValueError(
                            "The loader did not return a recording."
                        )

                    st.session_state["current_recording"] = rec
                    st.session_state["dataset_upload_name"] = safe_name

                    st.success(
                        f"Successfully loaded: {safe_name}"
                    )

                    show_recording_summary(rec)

                except Exception as error:
                    st.error(
                        f"Could not load the selected file: {error}"
                    )

        else:
            st.info(
                "No file selected. Choose an EDF or CSV file to begin."
            )

        # Show the currently active recording when available.
        active_recording = st.session_state.get(
            "current_recording"
        )

        if active_recording is not None:
            st.divider()
            st.markdown("#### Current Session Recording")

            active_name = st.session_state.get(
                "dataset_upload_name",
                "Active recording or demonstration dataset"
            )

            st.write(f"**File:** {active_name}")

            if st.button("Inspect Current Recording"):
                show_recording_summary(active_recording)

    # ==================================================
    # TAB 2 - SAMPLE DATASETS
    # ==================================================

    with tab_sample:
        st.subheader("Built-in Demonstration Datasets")

        st.write(
            "Load a sample recording to explore the application "
            "without uploading an external dataset."
        )

        sample_dir = Path(config.SAMPLE_DATA_DIR)

        sample_files = sorted(
            list(sample_dir.glob("*.csv")) +
            list(sample_dir.glob("*.edf"))
        )

        if sample_files:

            selected_file = st.selectbox(
                "Select a sample dataset",
                sample_files,
                format_func=lambda path: path.name
            )

            st.caption(
                "These files are provided for application testing. "
                "Check their source and annotations before using them "
                "in any model experiment."
            )

            if st.button(
                "Load Sample Dataset",
                type="primary",
                use_container_width=True
            ):

                try:
                    with st.spinner("Loading sample dataset..."):
                        rec = load_recording(str(selected_file))

                    if rec is None:
                        raise ValueError(
                            "The loader did not return a recording."
                        )

                    st.session_state["current_recording"] = rec
                    st.session_state["dataset_upload_name"] = (
                        selected_file.name
                    )

                    st.success(
                        f"Loaded {selected_file.name}"
                    )

                    show_recording_summary(rec)

                except Exception as error:
                    st.error(
                        f"Could not load sample dataset: {error}"
                    )

        else:
            st.info(
                "No sample datasets were found in the sample data folder."
            )

            if st.button("Generate Demonstration Datasets"):
                try:
                    from utils.helpers import create_default_sample_datasets

                    with st.spinner("Generating sample datasets..."):
                        create_default_sample_datasets()

                    st.success("Sample dataset generation completed.")
                    st.rerun()

                except Exception as error:
                    st.error(
                        f"Could not generate sample datasets: {error}"
                    )

    # ==================================================
    # TAB 3 - DATASET GUIDE
    # ==================================================

    with tab_guide:
        st.subheader("Dataset Format Guide")

        st.write(
            "The following formats and public datasets are relevant "
            "to the project."
        )

        with st.container(border=True):
            st.markdown("#### 1. EDF / EDF+")

            st.write(
                "European Data Format is commonly used to store "
                "physiological recordings such as EEG and ECG."
            )

            st.markdown(
                "- Contains signal channels and recording information."
                "\n- Channel names help identify EEG and ECG signals."
                "\n- EDF+ may also contain recording annotations."
            )

        with st.container(border=True):
            st.markdown("#### 2. CSV Format")

            st.write(
                "The application supports CSV recordings when the "
                "data loader can identify the required signal columns."
            )

            st.markdown("**Expected example structure:**")

            example_df = pd.DataFrame({
                "time_sec": [0.0000, 0.0039, 0.0078],
                "EEG_F3": [12.4, 13.1, 11.8],
                "EEG_F4": [10.2, 11.5, 12.0],
                "ECG": [0.12, 0.14, 0.11]
            })

            st.dataframe(
                example_df,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Illustrative values only. Confirm the expected "
                "column names, units and sampling frequency against "
                "the actual data loader."
            )

        with st.container(border=True):
            st.markdown("#### 3. CHB-MIT Scalp EEG Database")

            st.write(
                "A public EEG database available through PhysioNet, "
                "containing recordings from people with epilepsy."
            )

            st.markdown(
                "- EEG recordings are provided in EDF format."
                "\n- Seizure onset and offset information is available "
                "for annotated recordings."
                "\n- ECG availability should be checked for each "
                "individual recording."
            )

        with st.container(border=True):
            st.markdown("#### 4. Temple University Seizure Corpus")

            st.write(
                "A large research collection of EEG recordings "
                "used in seizure-related studies."
            )

            st.markdown(
                "- Contains EEG recordings from multiple patients."
                "\n- Recording formats and annotations vary by release."
                "\n- Check the dataset documentation before processing."
            )

        st.divider()

        st.subheader("Important Validation Checks")

        checks = [
            "EEG channels are correctly identified",
            "ECG channel availability is checked",
            "Sampling frequency is valid",
            "Recording duration is available",
            "Signal values and annotations are inspected",
            "Missing or invalid values are checked"
        ]

        for check in checks:
            st.markdown(f"- {check}")

        st.warning(
            "A successful file upload does not guarantee that the "
            "recording is suitable for seizure prediction. "
            "Signal quality, annotations, patient information and "
            "sampling details require further verification."
        )


if __name__ == "__main__":
    render()