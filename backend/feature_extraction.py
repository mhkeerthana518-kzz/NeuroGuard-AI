
"""
NeuroGuard AI - Feature Extraction Module
=========================================
Extracts EEG statistical and spectral features,
along with ECG and HRV features from signal windows.

Academic demonstration module. Not clinically validated.
"""

import numpy as np
from scipy import signal, stats
from typing import Dict, List, Tuple, Optional, Any

import config


def _trapezoid(y, x=None):
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x)) if x is not None else float(np.trapezoid(y))
    return float(np.trapz(y, x)) if x is not None else float(np.trapz(y))


def _clean_signal(sig):
    sig = np.asarray(sig, dtype=float).flatten()
    return sig[np.isfinite(sig)]


def extract_eeg_window_features(
    eeg_window: Dict[str, np.ndarray],
    fs: float
) -> Tuple[np.ndarray, List[str]]:

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    values = []
    names = []

    for ch_name, raw_sig in eeg_window.items():

        sig = _clean_signal(raw_sig)

        if len(sig) < 4:
            continue

        mean_val = float(np.mean(sig))
        std_val = float(np.std(sig))
        var_val = float(np.var(sig))
        min_val = float(np.min(sig))
        max_val = float(np.max(sig))
        p2p_val = max_val - min_val
        rms_val = float(np.sqrt(np.mean(sig ** 2)))

        skew_val = float(stats.skew(sig)) if std_val > 0 else 0.0
        kurt_val = float(stats.kurtosis(sig)) if std_val > 0 else 0.0

        zcr = float(
            np.sum(np.diff(np.signbit(sig - mean_val)) != 0) / len(sig)
        )

        line_length = float(np.sum(np.abs(np.diff(sig))))

        time_features = [
            ("mean", mean_val),
            ("std", std_val),
            ("var", var_val),
            ("p2p", p2p_val),
            ("rms", rms_val),
            ("skew", skew_val),
            ("kurt", kurt_val),
            ("zcr", zcr),
            ("line_length", line_length)
        ]

        for feature, value in time_features:
            names.append(f"{ch_name}_{feature}")
            values.append(value if np.isfinite(value) else 0.0)

        nperseg = min(len(sig), max(2, int(fs * 2)))

        freqs, psd = signal.welch(
            sig,
            fs=fs,
            nperseg=nperseg,
            scaling="density"
        )

        total_power = _trapezoid(psd, freqs) if len(freqs) > 1 else 0.0
        total_power = max(total_power, 1e-12)

        band_powers = {}

        for band, (low, high) in config.FREQ_BANDS.items():

            mask = (freqs >= low) & (freqs <= high)

            power = (
                _trapezoid(psd[mask], freqs[mask])
                if np.sum(mask) >= 2 else 0.0
            )

            power = max(0.0, power)
            band_powers[band] = power

            names.extend([
                f"{ch_name}_{band}_abs_power",
                f"{ch_name}_{band}_rel_power"
            ])

            values.extend([
                power,
                power / total_power
            ])

        slow = band_powers.get("delta", 0.0) + band_powers.get("theta", 0.0)
        fast = band_powers.get("alpha", 0.0) + band_powers.get("beta", 0.0)

        ratio = slow / fast if fast > 1e-12 else 0.0

        names.append(f"{ch_name}_slow_fast_ratio")
        values.append(ratio)

        psd_sum = np.sum(psd)

        if psd_sum > 0:
            normalized = psd / psd_sum
            normalized = normalized[normalized > 0]
            entropy = float(-np.sum(normalized * np.log2(normalized)))
        else:
            entropy = 0.0

        names.append(f"{ch_name}_spectral_entropy")
        values.append(entropy)

    return np.nan_to_num(
        np.asarray(values, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ), names


def detect_r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:

    ecg = _clean_signal(ecg)

    if not np.isfinite(fs) or fs <= 0:
        return np.array([], dtype=int)

    if len(ecg) < int(fs * 2) or fs <= 40:
        return np.array([], dtype=int)

    nyquist = fs / 2

    low = 5.0 / nyquist
    high = min(20.0 / nyquist, 0.99)

    if low >= high:
        return np.array([], dtype=int)

    try:
        b, a = signal.butter(
            2, [low, high], btype="bandpass"
        )

        filtered = signal.filtfilt(b, a, ecg)

        squared = np.diff(filtered) ** 2

        win_len = max(1, int(0.12 * fs))
        kernel = np.ones(win_len) / win_len

        integrated = np.convolve(
            squared, kernel, mode="same"
        )

        min_distance = max(1, int(0.27 * fs))
        threshold = np.mean(integrated) + 0.5 * np.std(integrated)

        peaks, _ = signal.find_peaks(
            integrated,
            distance=min_distance,
            height=threshold
        )

        return peaks

    except ValueError:
        return np.array([], dtype=int)


def extract_ecg_window_features(
    ecg_window: Optional[np.ndarray],
    fs: float
) -> Tuple[np.ndarray, List[str]]:

    names = [
        "ECG_mean", "ECG_std", "ECG_var", "ECG_energy",
        "ECG_heart_rate_bpm", "ECG_mean_rr_ms",
        "ECG_sdnn_ms", "ECG_rmssd_ms", "ECG_pnn50",
        "ECG_lf_power", "ECG_hf_power", "ECG_lf_hf_ratio"
    ]

    values = np.zeros(len(names), dtype=np.float32)

    if ecg_window is None or not np.isfinite(fs) or fs <= 0:
        return values, names

    ecg = _clean_signal(ecg_window)

    if len(ecg) < 4:
        return values, names

    mean_val = float(np.mean(ecg))
    std_val = float(np.std(ecg))
    var_val = float(np.var(ecg))
    energy = float(np.mean(ecg ** 2))

    peaks = detect_r_peaks(ecg, fs)

    hr = mean_rr = sdnn = rmssd = pnn50 = 0.0

    if len(peaks) >= 3:

        rr_ms = np.diff(peaks) / fs * 1000.0

        valid_rr = rr_ms[
            (rr_ms >= 300.0) & (rr_ms <= 2000.0)
        ]

        if len(valid_rr) >= 2:

            mean_rr = float(np.mean(valid_rr))
            hr = 60000.0 / mean_rr if mean_rr > 0 else 0.0

            sdnn = float(np.std(valid_rr, ddof=1))

            differences = np.diff(valid_rr)

            if len(differences) > 0:
                rmssd = float(np.sqrt(np.mean(differences ** 2)))
                pnn50 = float(
                    np.mean(np.abs(differences) > 50.0) * 100.0
                )

    # LF/HF estimates are not reliable from short ECG windows.
    # Leave them unavailable rather than presenting misleading values.
    lf_power = 0.0
    hf_power = 0.0
    lf_hf_ratio = 0.0

    values = np.asarray([
        mean_val, std_val, var_val, energy,
        hr, mean_rr, sdnn, rmssd, pnn50,
        lf_power, hf_power, lf_hf_ratio
    ], dtype=np.float32)

    return np.nan_to_num(
        values, nan=0.0, posinf=0.0, neginf=0.0
    ), names


def extract_features_from_segments(
    segments: List[Any],
    fs: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], np.ndarray]:

    eeg_rows = []
    multi_rows = []
    labels = []
    timestamps = []

    eeg_names = []
    ecg_names = []

    for seg in segments:

        eeg_features, current_eeg_names = extract_eeg_window_features(
            seg.eeg_window, fs
        )

        ecg_features, current_ecg_names = extract_ecg_window_features(
            seg.ecg_window, fs
        )

        if not eeg_names:
            eeg_names = current_eeg_names
            ecg_names = current_ecg_names

        if current_eeg_names != eeg_names or current_ecg_names != ecg_names:
            raise ValueError("Feature names differ between segments.")

        eeg_rows.append(eeg_features)

        multi_rows.append(
            np.concatenate([eeg_features, ecg_features])
        )

        labels.append(seg.label)
        timestamps.append(seg.center_time_sec)

    if not eeg_rows:
        raise ValueError("No valid segments available for feature extraction.")

    X_eeg = np.vstack(eeg_rows).astype(np.float32)
    X_multi = np.vstack(multi_rows).astype(np.float32)

    y = np.asarray(labels, dtype=int)
    timestamps = np.asarray(timestamps, dtype=np.float32)

    multimodal_names = eeg_names + ecg_names

    return (
        X_eeg,
        X_multi,
        y,
        eeg_names,
        multimodal_names,
        timestamps
    )
