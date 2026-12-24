
"""
NeuroGuard AI - Signal Preprocessing
EEG/ECG filtering, cleaning and normalization.
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple, Optional
import config


class Preprocessor:
    def __init__(
        self,
        eeg_low=config.EEG_BANDPASS_LOW,
        eeg_high=config.EEG_BANDPASS_HIGH,
        eeg_order=config.EEG_FILTER_ORDER,
        ecg_low=config.ECG_BANDPASS_LOW,
        ecg_high=config.ECG_BANDPASS_HIGH,
        ecg_order=config.ECG_FILTER_ORDER,
        notch_freq=config.NOTCH_FREQ,
        notch_q=config.NOTCH_QUALITY_FACTOR
    ):
        self.eeg_low = eeg_low
        self.eeg_high = eeg_high
        self.eeg_order = eeg_order
        self.ecg_low = ecg_low
        self.ecg_high = ecg_high
        self.ecg_order = ecg_order
        self.notch_freq = notch_freq
        self.notch_q = notch_q

        self.eeg_means = {}
        self.eeg_stds = {}
        self.ecg_mean = 0.0
        self.ecg_std = 1.0
        self.is_fitted = False

    def inspect_and_clean_signal(self, sig):
        arr = np.asarray(sig, dtype=float).copy()

        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Signal must be a non-empty 1D array.")

        invalid = ~np.isfinite(arr)
        count = int(np.sum(invalid))

        if count == arr.size:
            raise ValueError("Signal contains no valid samples.")

        if count:
            valid_values = arr[~invalid]
            arr[invalid] = np.mean(valid_values)

        # No fixed voltage clipping: EEG and ECG units may differ.
        return arr, {
            "total_samples": int(arr.size),
            "nan_inf_repaired": count,
            "outliers_clipped": 0
        }

    def clean_signal(self, sig):
        return self.inspect_and_clean_signal(sig)[0]

    def _validate_filter(self, sig, fs, order):
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Sampling frequency must be positive.")

        if order < 1:
            raise ValueError("Filter order must be at least 1.")

        if len(sig) < 4:
            raise ValueError("Signal is too short for filtering.")

    def apply_bandpass(self, sig, fs, lowcut, highcut, order=4):
        self._validate_filter(sig, fs, order)

        nyquist = fs / 2

        if lowcut <= 0 or highcut <= lowcut or highcut >= nyquist:
            raise ValueError(
                f"Invalid bandpass limits. Require 0 < lowcut < "
                f"highcut < Nyquist ({nyquist:.2f} Hz)."
            )

        sos = signal.butter(
            order,
            [lowcut, highcut],
            btype="bandpass",
            fs=fs,
            output="sos"
        )

        return signal.sosfiltfilt(sos, sig)

    def apply_notch(self, sig, fs, notch_freq=50.0, q=30.0):
        self._validate_filter(sig, fs, 1)

        if notch_freq <= 0 or q <= 0:
            raise ValueError("Notch frequency and Q must be positive.")

        if notch_freq >= fs / 2:
            return sig

        b, a = signal.iirnotch(notch_freq, q, fs=fs)
        return signal.filtfilt(b, a, sig)

    def preprocess_eeg_channel(self, sig, fs):
        cleaned = self.clean_signal(sig)
        filtered = self.apply_bandpass(
            cleaned, fs, self.eeg_low, self.eeg_high, self.eeg_order
        )
        return self.apply_notch(
            filtered, fs, self.notch_freq, self.notch_q
        )

    def preprocess_ecg_signal(self, sig, fs):
        cleaned = self.clean_signal(sig)
        filtered = self.apply_bandpass(
            cleaned, fs, self.ecg_low, self.ecg_high, self.ecg_order
        )
        return self.apply_notch(
            filtered, fs, self.notch_freq, self.notch_q
        )

    def fit_normalizer(self, eeg_signals, ecg_signal=None):
        if not eeg_signals:
            raise ValueError("No EEG signals provided for normalization.")

        self.eeg_means = {}
        self.eeg_stds = {}

        for ch, arr in eeg_signals.items():
            arr = np.asarray(arr, dtype=float)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid EEG data in channel {ch}.")

            self.eeg_means[ch] = float(np.mean(arr))
            std = float(np.std(arr))
            self.eeg_stds[ch] = std if std > 1e-6 else 1.0

        if ecg_signal is not None:
            arr = np.asarray(ecg_signal, dtype=float)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError("Invalid ECG data for normalization.")

            self.ecg_mean = float(np.mean(arr))
            std = float(np.std(arr))
            self.ecg_std = std if std > 1e-6 else 1.0

        self.is_fitted = True

    def transform_eeg(self, eeg_signals):
        if not self.is_fitted:
            raise ValueError("Fit the normalizer on training data first.")

        result = {}
        for ch, arr in eeg_signals.items():
            if ch not in self.eeg_means:
                raise ValueError(f"No training statistics for channel {ch}.")

            result[ch] = (
                arr - self.eeg_means[ch]
            ) / self.eeg_stds[ch]

        return result

    def transform_ecg(self, ecg_signal):
        if not self.is_fitted:
            raise ValueError("Fit the normalizer on training data first.")

        return (ecg_signal - self.ecg_mean) / self.ecg_std

    def process_recording(
        self,
        eeg_signals,
        ecg_signal,
        fs_eeg,
        fs_ecg=None,
        normalize=False
    ) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:

        if not eeg_signals:
            raise ValueError("No EEG channels provided.")

        filtered_eeg = {
            ch: self.preprocess_eeg_channel(arr, fs_eeg)
            for ch, arr in eeg_signals.items()
        }

        filtered_ecg = None
        if ecg_signal is not None and len(ecg_signal) > 0:
            effective_fs = fs_ecg if fs_ecg is not None else fs_eeg
            filtered_ecg = self.preprocess_ecg_signal(
                ecg_signal, effective_fs
            )

        if normalize:
            filtered_eeg = self.transform_eeg(filtered_eeg)

            if filtered_ecg is not None:
                filtered_ecg = self.transform_ecg(filtered_ecg)

        return filtered_eeg, filtered_ecg
