
"""
NeuroGuard AI - Data Loader Module
==================================
Loads and validates EEG/ECG recordings in EDF and CSV formats.
Uses MNE for EDF/EDF+ support and Pandas for CSV files.

The model uses a fixed EEG channel order:
F3, F4, C3, C4.

Academic demonstration only. Not clinically validated.
"""

import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List

import config


# Must match the channel names and order used by synthetic training.
SELECTED_EEG_CHANNELS = ["F3", "F4", "C3", "C4"]


def _anonymize_identifier(raw_text: str, prefix: str = "SUBJ") -> str:
    digest = hashlib.sha256(
        str(raw_text).strip().encode("utf-8", errors="ignore")
    ).hexdigest()[:8].upper()
    return f"{prefix}-ANON-{digest}"


def _normalize_channel_name(channel_name: str) -> str:
    """Normalizes common EEG channel naming variations."""

    name = str(channel_name).upper().strip()

    for suffix in ["-REF", "_REF", "-LEAD", "_LEAD"]:
        name = name.replace(suffix, "")

    name = (
        name.replace("EEG", "")
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )

    return name


class RecordingData:
    """Standardized container for physiological recording data."""

    def __init__(
        self,
        time: np.ndarray,
        eeg_signals: Dict[str, np.ndarray],
        ecg_signal: Optional[np.ndarray],
        fs_eeg: float,
        fs_ecg: Optional[float],
        duration_sec: float,
        channel_names: List[str],
        annotations: Optional[List[Dict[str, Any]]] = None,
        is_simulated: bool = False,
        file_path: Optional[str] = None,
        anonymized_patient_id: Optional[str] = None,
        recording_id: Optional[str] = None
    ):
        self.time = np.asarray(time, dtype=float)
        self.eeg_signals = eeg_signals
        self.ecg_signal = ecg_signal
        self.fs_eeg = float(fs_eeg)
        self.fs_ecg = float(fs_ecg if fs_ecg is not None else fs_eeg)
        self.duration_sec = float(duration_sec)
        self.channel_names = channel_names
        self.annotations = annotations or []
        self.is_simulated = is_simulated
        self.file_path = file_path

        source_name = Path(file_path).stem if file_path else "SESSION_DEMO"

        self.anonymized_patient_id = (
            anonymized_patient_id
            or _anonymize_identifier(source_name, "SUBJ")
        )

        self.recording_id = (
            recording_id
            or _anonymize_identifier(file_path or source_name, "REC")
        )

    @property
    def n_samples(self):
        return len(self.time)

    @property
    def has_eeg(self):
        return len(self.eeg_signals) > 0

    @property
    def has_ecg(self):
        return self.ecg_signal is not None and len(self.ecg_signal) > 0

    @property
    def paired_modalities(self):
        return self.has_eeg and self.has_ecg

    def summary(self):
        return {
            "recording_id": self.recording_id,
            "anonymized_patient_id": self.anonymized_patient_id,
            "duration_sec": round(self.duration_sec, 2),
            "duration_min": round(self.duration_sec / 60, 2),
            "n_samples": self.n_samples,
            "fs_eeg": self.fs_eeg,
            "fs_ecg": self.fs_ecg,
            "eeg_channel_count": len(self.eeg_signals),
            "eeg_channels": list(self.eeg_signals.keys()),
            "has_ecg": self.has_ecg,
            "paired_modalities": self.paired_modalities,
            "annotation_count": len(self.annotations),
            "is_simulated": self.is_simulated
        }


def identify_channel_type(channel_name: str) -> str:
    """Classifies channels as EEG, ECG or other."""

    name = str(channel_name).strip().upper()

    if any(alias in name for alias in ["ECG", "EKG", "HEART", "CARD"]):
        return "ecg"

    normalized = _normalize_channel_name(name)

    if normalized in SELECTED_EEG_CHANNELS:
        return "eeg"

    if "EEG" in name:
        return "eeg"

    return "other"


def _validate_time(time_arr):
    """Checks that timestamps are valid and increasing."""

    time_arr = np.asarray(time_arr, dtype=float)

    if time_arr.ndim != 1 or len(time_arr) < 2:
        raise ValueError("Recording must contain at least two timestamps.")

    if not np.all(np.isfinite(time_arr)):
        raise ValueError("Time column contains invalid values.")

    differences = np.diff(time_arr)

    if np.any(differences <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    return time_arr, float(1.0 / np.median(differences))


def _make_time_array(length, fs):
    if length <= 0 or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid signal length or sampling frequency.")

    return np.arange(length, dtype=float) / fs


def load_csv_recording(file_path: str) -> RecordingData:
    """Loads EEG and ECG signals from a CSV recording."""

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("CSV file is empty.")

    df.columns = [str(c).strip() for c in df.columns]

    time_col = next(
        (
            c for c in df.columns
            if c.lower() in ["time", "time_sec", "timestamp", "t"]
        ),
        None
    )

    if time_col:
        time_arr, fs = _validate_time(
            pd.to_numeric(df[time_col], errors="coerce").to_numpy()
        )
    else:
        fs = float(config.DEFAULT_EEG_SAMPLING_RATE)
        time_arr = _make_time_array(len(df), fs)

    found_eeg = {}
    ecg_signal = None
    all_channels = []

    for column in df.columns:
        if column == time_col:
            continue

        values = pd.to_numeric(
            df[column], errors="coerce"
        ).to_numpy(dtype=float)

        if not np.any(np.isfinite(values)):
            continue

        all_channels.append(column)

        channel_type = identify_channel_type(column)

        if channel_type == "eeg":
            normalized = _normalize_channel_name(column)

            if normalized in SELECTED_EEG_CHANNELS:
                found_eeg[normalized] = values

        elif channel_type == "ecg" and ecg_signal is None:
            ecg_signal = values

    # Enforce the exact same channel order as training.
    missing = [
        channel for channel in SELECTED_EEG_CHANNELS
        if channel not in found_eeg
    ]

    if missing:
        raise ValueError(
            "CSV is missing required EEG channels: "
            + ", ".join(missing)
        )

    eeg_signals = {
        f"EEG_{channel}": found_eeg[channel]
        for channel in SELECTED_EEG_CHANNELS
    }

    duration = float(time_arr[-1] - time_arr[0])

    path = Path(file_path)

    is_simulated = (
        path.parent.resolve() == config.SAMPLE_DATA_DIR.resolve()
        or path.name.lower().startswith("sample_")
    )

    annotations = []

    if is_simulated and "preictal" in path.name.lower():
        annotations.append({
            "onset": round(duration + 180.0, 2),
            "duration": 60.0,
            "description": "Synthetic demonstration annotation"
        })

    return RecordingData(
        time=time_arr,
        eeg_signals=eeg_signals,
        ecg_signal=ecg_signal,
        fs_eeg=fs,
        fs_ecg=fs if ecg_signal is not None else None,
        duration_sec=duration,
        channel_names=all_channels,
        annotations=annotations,
        is_simulated=is_simulated,
        file_path=file_path,
        anonymized_patient_id=_anonymize_identifier(path.stem, "SUBJ"),
        recording_id=_anonymize_identifier(path.name, "REC")
    )


def load_edf_recording(file_path: str) -> RecordingData:
    """Loads EDF/EDF+ recordings using MNE."""

    try:
        import mne
    except ImportError as exc:
        raise RuntimeError(
            "MNE is required to load EDF files. Install it using "
            "'python -m pip install mne'."
        ) from exc

    try:
        raw = mne.io.read_raw_edf(
            file_path,
            preload=True,
            verbose=False
        )

        found_eeg = {}
        ecg_signal = None
        fs_eeg = None
        fs_ecg = None

        for index, channel in enumerate(raw.ch_names):
            channel_type = identify_channel_type(channel)

            if channel_type == "eeg":
                normalized = _normalize_channel_name(channel)

                if normalized not in SELECTED_EEG_CHANNELS:
                    continue

                values = raw.get_data(
                    picks=[index],
                    units="uV"
                )[0]

                found_eeg[normalized] = values
                fs_eeg = float(raw.info["sfreq"])

            elif channel_type == "ecg" and ecg_signal is None:
                values = raw.get_data(
                    picks=[index],
                    units="mV"
                )[0]

                ecg_signal = values
                fs_ecg = float(raw.info["sfreq"])

        missing = [
            channel for channel in SELECTED_EEG_CHANNELS
            if channel not in found_eeg
        ]

        if missing:
            raise ValueError(
                "EDF is missing required EEG channels: "
                + ", ".join(missing)
            )

        # Fixed order: F3, F4, C3, C4.
        eeg_signals = {
            f"EEG_{channel}": found_eeg[channel]
            for channel in SELECTED_EEG_CHANNELS
        }

        fs_eeg = fs_eeg or float(raw.info["sfreq"])
        times = raw.times.astype(float)

        duration = (
            float(times[-1] - times[0] + 1.0 / fs_eeg)
            if len(times) else 0.0
        )

        annotations = []

        for annotation in raw.annotations:
            annotations.append({
                "onset": float(annotation["onset"]),
                "duration": float(annotation["duration"]),
                "description": str(annotation["description"])
            })

        path = Path(file_path)

        subject_info = raw.info.get("subject_info") or {}
        subject_id = (
            subject_info.get("his_id")
            or subject_info.get("id")
            or path.stem
        )

        return RecordingData(
            time=times,
            eeg_signals=eeg_signals,
            ecg_signal=ecg_signal,
            fs_eeg=fs_eeg,
            fs_ecg=fs_ecg,
            duration_sec=duration,
            channel_names=raw.ch_names,
            annotations=annotations,
            is_simulated=False,
            file_path=file_path,
            anonymized_patient_id=_anonymize_identifier(
                str(subject_id), "SUBJ"
            ),
            recording_id=_anonymize_identifier(path.name, "REC")
        )

    except Exception as exc:
        raise RuntimeError(
            f"Failed to load EDF recording: {exc}"
        ) from exc


def load_recording(file_path: str) -> RecordingData:
    """Validates a file and loads its recording."""

    path = config.validate_file_path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Recording file not found: {file_path}"
        )

    extension = path.suffix.lower()

    if extension == ".csv":
        return load_csv_recording(str(path))

    if extension == ".edf":
        return load_edf_recording(str(path))

    raise ValueError(
        f"Unsupported file format '{extension}'. "
        "Expected .edf or .csv."
    )