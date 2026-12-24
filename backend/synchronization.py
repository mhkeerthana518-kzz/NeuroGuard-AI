
"""
NeuroGuard AI - Signal Synchronization Module
Resamples EEG and ECG signals to a common sampling frequency.
"""

import numpy as np
from scipy import signal
from fractions import Fraction
from typing import Dict, Tuple, Optional
import config


class SignalSynchronizer:
    def __init__(self, target_fs=config.COMMON_TARGET_SAMPLING_RATE):
        if not np.isfinite(target_fs) or target_fs <= 0:
            raise ValueError("Target sampling rate must be positive.")

        self.target_fs = float(target_fs)

    def resample_signal(self, sig, orig_fs, target_fs):
        """Resample a signal using polyphase filtering."""

        arr = np.asarray(sig, dtype=float)

        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Signal must be a non-empty 1D array.")

        if not np.all(np.isfinite(arr)):
            raise ValueError("Signal contains NaN or infinite values.")

        if not np.isfinite(orig_fs) or orig_fs <= 0:
            raise ValueError("Original sampling rate must be positive.")

        if not np.isfinite(target_fs) or target_fs <= 0:
            raise ValueError("Target sampling rate must be positive.")

        if np.isclose(orig_fs, target_fs):
            return arr.copy()

        ratio = Fraction(
            float(target_fs / orig_fs)
        ).limit_denominator(10000)

        return signal.resample_poly(
            arr,
            ratio.numerator,
            ratio.denominator
        )

    def synchronize_streams(
        self,
        eeg_signals: Dict[str, np.ndarray],
        ecg_signal: Optional[np.ndarray],
        fs_eeg: float,
        fs_ecg: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], float]:

        if not eeg_signals:
            raise ValueError("No EEG signals provided.")

        if not np.isfinite(fs_eeg) or fs_eeg <= 0:
            raise ValueError("Invalid EEG sampling rate.")

        effective_fs_ecg = fs_ecg if fs_ecg is not None else fs_eeg

        resampled_eeg = {}

        for channel, arr in eeg_signals.items():
            if arr is None or len(arr) == 0:
                raise ValueError(f"EEG channel {channel} is empty.")

            resampled_eeg[channel] = self.resample_signal(
                arr, fs_eeg, self.target_fs
            )

        min_len = min(len(arr) for arr in resampled_eeg.values())

        resampled_ecg = None

        if ecg_signal is not None:
            if len(ecg_signal) == 0:
                raise ValueError("ECG signal is empty.")

            resampled_ecg = self.resample_signal(
                ecg_signal,
                effective_fs_ecg,
                self.target_fs
            )

            min_len = min(min_len, len(resampled_ecg))

        if min_len == 0:
            raise ValueError("No overlapping samples available.")

        synced_eeg = {
            channel: arr[:min_len]
            for channel, arr in resampled_eeg.items()
        }

        synced_ecg = (
            resampled_ecg[:min_len]
            if resampled_ecg is not None
            else None
        )

        time_array = np.arange(min_len) / self.target_fs

        return time_array, synced_eeg, synced_ecg, self.target_fs

    def validate_patient_match(
        self,
        eeg_patient_id: str,
        ecg_patient_id: str
    ) -> bool:
        """Checks whether EEG and ECG belong to the same patient."""

        if not eeg_patient_id or not ecg_patient_id:
            return False

        return (
            eeg_patient_id.strip().lower()
            == ecg_patient_id.strip().lower()
        )
