
"""
NeuroGuard AI - Helpers and Utilities
=====================================
File validation, metrics storage and synthetic EEG/ECG generation.
Synthetic signals are for demonstration and software testing only.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import config


def validate_file_path(file_path: str) -> Tuple[bool, str]:
    """Validates EDF and CSV recording files."""

    if not file_path:
        return False, "No file path provided."

    path = Path(file_path)

    if not path.is_file():
        return False, f"File does not exist: {file_path}"

    if path.suffix.lower() not in [".edf", ".csv"]:
        return False, "Only EDF and CSV files are supported."

    if path.stat().st_size == 0:
        return False, "The selected file is empty."

    return True, "File path is valid."


def _convert_numpy(obj):
    """Converts NumPy values into JSON-compatible values."""

    if isinstance(obj, dict):
        return {str(k): _convert_numpy(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return _convert_numpy(obj.tolist())

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        value = float(obj)
        return value if np.isfinite(value) else None

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, float) and not np.isfinite(obj):
        return None

    return obj


def save_metrics(
    metrics_dict: Dict[str, Any],
    file_path: Path = config.METRICS_HISTORY_PATH
) -> bool:
    """Saves model evaluation metrics as JSON."""

    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        cleaned = _convert_numpy(metrics_dict)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(cleaned, file, indent=4, allow_nan=False)

        return True

    except (OSError, TypeError, ValueError) as error:
        print(f"Error saving metrics: {error}")
        return False


def load_metrics(
    file_path: Path = config.METRICS_HISTORY_PATH
) -> Optional[Dict[str, Any]]:
    """Loads previously saved metrics."""

    try:
        path = Path(file_path)

        if not path.is_file():
            return None

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        print(f"Error loading metrics: {error}")
        return None


def generate_synthetic_eeg_ecg(
    duration_sec: float = 60.0,
    fs: float = 256.0,
    state: str = "interictal",
    random_seed: int = 42,
    add_realistic_artifacts: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Generates synthetic EEG and ECG signals for demonstration.

    These signals are NOT real patient recordings and must not be
    used for clinical decisions or scientific validation.
    """

    if not np.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("Duration must be positive.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate must be positive.")

    if state not in ["interictal", "preictal"]:
        raise ValueError("State must be interictal or preictal.")

    n_samples = int(duration_sec * fs)

    if n_samples < 100:
        raise ValueError("Recording is too short for signal generation.")

    rng = np.random.default_rng(random_seed)
    time = np.arange(n_samples) / fs

    # Synthetic EEG components.
    alpha = 15 * np.sin(
        2 * np.pi * 10 * time + rng.uniform(0, 2 * np.pi)
    )
    beta = 5 * np.sin(
        2 * np.pi * 20 * time + rng.uniform(0, 2 * np.pi)
    )
    theta = 8 * np.sin(
        2 * np.pi * 6 * time + rng.uniform(0, 2 * np.pi)
    )
    delta = 12 * np.sin(2 * np.pi * 2 * time)

    eeg_f3 = alpha + beta * 0.7 + theta * 0.5 + rng.normal(0, 4, n_samples)
    eeg_f4 = alpha * 0.95 + beta * 0.8 + theta * 0.6 + rng.normal(0, 4, n_samples)
    eeg_c3 = alpha * 0.8 + theta * 0.9 + delta * 0.6 + rng.normal(0, 4, n_samples)
    eeg_c4 = alpha * 0.85 + theta * 0.85 + delta * 0.65 + rng.normal(0, 4, n_samples)

    if state == "preictal":
        burst = (
            30 * np.sin(2 * np.pi * 3.5 * time)
            * (np.sin(2 * np.pi * 0.2 * time) > 0.35)
        )

        spike_count = min(n_samples, int(duration_sec * 1.2))
        spike_indices = rng.choice(
            n_samples, size=spike_count, replace=False
        )

        spikes = np.zeros(n_samples)
        pattern = np.array([5, 15, 40, 70, -25, -12, -4, 0, 0, 0])

        for index in spike_indices:
            end = min(index + len(pattern), n_samples)
            spikes[index:end] += pattern[:end - index]

        eeg_f3 = eeg_f3 * 0.75 + burst * 0.8 + spikes * 0.5
        eeg_f4 = eeg_f4 * 0.75 + burst * 0.8 + spikes * 0.5
        eeg_c3 = eeg_c3 * 0.65 + burst + spikes * 0.7
        eeg_c4 = eeg_c4 * 0.65 + burst + spikes * 0.7

    elif add_realistic_artifacts:
        mask = (
            np.sin(2 * np.pi * 0.09 * time + rng.uniform(0, np.pi))
            > 0.72
        )

        artifact = (
            18 * np.sin(2 * np.pi * 3.2 * time)
            + rng.normal(0, 14, n_samples)
        ) * mask

        eeg_f3 += artifact * 0.9
        eeg_f4 += artifact * 0.85
        eeg_c3 += artifact * 0.7
        eeg_c4 += artifact * 0.7

    # Synthetic ECG waveform.
    base_hr = (
        rng.uniform(86, 96) if state == "preictal"
        else rng.uniform(68, 78)
    )

    ecg = np.zeros(n_samples)
    current_time = 0.2

    while current_time < duration_sec - 0.2:
        beat_time = current_time

        # Simplified P, Q, R, S and T wave components.
        ecg += 0.15 * np.exp(
            -((time - (beat_time - 0.16)) ** 2) / (2 * 0.02 ** 2)
        )
        ecg -= 0.15 * np.exp(
            -((time - (beat_time - 0.04)) ** 2) / (2 * 0.01 ** 2)
        )
        ecg += 1.20 * np.exp(
            -((time - beat_time) ** 2) / (2 * 0.015 ** 2)
        )
        ecg -= 0.25 * np.exp(
            -((time - (beat_time + 0.04)) ** 2) / (2 * 0.012 ** 2)
        )
        ecg += 0.30 * np.exp(
            -((time - (beat_time + 0.20)) ** 2) / (2 * 0.04 ** 2)
        )

        rr = 60 / base_hr + rng.normal(
            0, 0.01 if state == "preictal" else 0.03
        )

        current_time += max(rr, 0.3)

    ecg += 0.05 * np.sin(2 * np.pi * 0.1 * time)
    ecg += rng.normal(0, 0.03, n_samples)

    df = pd.DataFrame({
        "time_sec": time,
        "EEG_F3": eeg_f3,
        "EEG_F4": eeg_f4,
        "EEG_C3": eeg_c3,
        "EEG_C4": eeg_c4,
        "ECG": ecg
    })

    metadata = {
        "is_simulated": True,
        "state": state,
        "sampling_rate": fs,
        "duration_sec": duration_sec,
        "channels": list(df.columns[1:]),
        "eeg_channels": ["EEG_F3", "EEG_F4", "EEG_C3", "EEG_C4"],
        "ecg_channels": ["ECG"],
        "source": "Synthetic Demonstration Generator",
        "clinical_validation": False
    }

    return df, metadata


def create_default_sample_datasets():
    """Creates sample synthetic datasets if they do not exist."""

    sample_dir = config.SAMPLE_DATA_DIR
    sample_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "sample_interictal_recording.csv": ("interictal", 101),
        "sample_preictal_recording.csv": ("preictal", 202)
    }

    for filename, (state, seed) in datasets.items():
        file_path = sample_dir / filename

        if not file_path.exists():
            df, _ = generate_synthetic_eeg_ecg(
                duration_sec=120.0,
                fs=256.0,
                state=state,
                random_seed=seed
            )

            df.to_csv(file_path, index=False)
            print(f"Generated sample dataset: {file_path}")
