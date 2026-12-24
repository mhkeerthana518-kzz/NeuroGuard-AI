
"""
NeuroGuard AI - Signal Segmentation Module
==========================================
Divides EEG and ECG signals into sliding windows.

Labels:
0 = Interictal
1 = Preictal
-1 = Excluded
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any

import config


class WindowSegment:
    """Stores one segmented EEG and ECG window."""

    def __init__(
        self,
        start_time_sec: float,
        end_time_sec: float,
        eeg_window: Dict[str, np.ndarray],
        ecg_window: Optional[np.ndarray],
        label: int,
        state_name: str
    ):
        self.start_time_sec = start_time_sec
        self.end_time_sec = end_time_sec
        self.center_time_sec = (start_time_sec + end_time_sec) / 2.0
        self.eeg_window = eeg_window
        self.ecg_window = ecg_window
        self.label = label
        self.state_name = state_name


class SignalSegmenter:
    """Segments synchronized signals and assigns window labels."""

    def __init__(
        self,
        window_len_sec: float = config.WINDOW_LENGTH_SEC,
        step_len_sec: float = config.WINDOW_STEP_SEC,
        preictal_duration_min: float = config.PREICTAL_DURATION_MIN,
        sph_min: float = config.SPH_MIN,
        postictal_exclusion_min: float = config.POSTICTAL_EXCLUSION_MIN
    ):
        if window_len_sec <= 0 or step_len_sec <= 0:
            raise ValueError("Window and step durations must be positive.")

        if preictal_duration_min < 0 or sph_min < 0 or postictal_exclusion_min < 0:
            raise ValueError("Exclusion and preictal durations cannot be negative.")

        self.window_len_sec = window_len_sec
        self.step_len_sec = step_len_sec
        self.preictal_duration_sec = preictal_duration_min * 60.0
        self.sph_sec = sph_min * 60.0
        self.postictal_exclusion_sec = postictal_exclusion_min * 60.0

    def label_window(
        self,
        win_start: float,
        win_end: float,
        seizure_intervals: List[Tuple[float, float]]
    ) -> Tuple[int, str]:
        """Assigns a label using seizure annotation intervals."""

        if not seizure_intervals:
            return 0, "interictal"

        # Exclusion periods take priority over preictal labels.
        for onset, offset in seizure_intervals:

            if win_start < offset and win_end > onset:
                return -1, "ictal_excluded"

            post_end = offset + self.postictal_exclusion_sec

            if win_start < post_end and win_end > offset:
                return -1, "postictal_excluded"

            preictal_end = onset - self.sph_sec

            if win_start < onset and win_end > preictal_end:
                return -1, "sph_buffer"

        # Check preictal intervals after exclusions.
        for onset, offset in seizure_intervals:

            preictal_start = (
                onset - self.preictal_duration_sec - self.sph_sec
            )
            preictal_end = onset - self.sph_sec

            if win_start < preictal_end and win_end > preictal_start:
                return 1, "preictal"

        return 0, "interictal"

    def segment_recording(
        self,
        time_arr: np.ndarray,
        eeg_signals: Dict[str, np.ndarray],
        ecg_signal: Optional[np.ndarray],
        fs: float,
        seizure_intervals: Optional[List[Tuple[float, float]]] = None,
        exclude_non_training: bool = True,
        explicit_state: Optional[str] = None
    ) -> List[WindowSegment]:
        """Creates sliding windows and assigns labels."""

        time_arr = np.asarray(time_arr, dtype=float)

        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Sampling frequency must be positive.")

        if time_arr.ndim != 1 or len(time_arr) < 2:
            raise ValueError("Invalid time array.")

        if not np.all(np.isfinite(time_arr)):
            raise ValueError("Time array contains invalid values.")

        if np.any(np.diff(time_arr) <= 0):
            raise ValueError("Time values must be strictly increasing.")

        if not eeg_signals:
            raise ValueError("At least one EEG channel is required.")

        for channel, values in eeg_signals.items():
            if len(values) != len(time_arr):
                raise ValueError(
                    f"EEG channel {channel} has a different signal length."
                )

        if ecg_signal is not None and len(ecg_signal) != len(time_arr):
            raise ValueError("ECG and EEG signal lengths do not match.")

        samples_per_win = int(round(self.window_len_sec * fs))
        samples_per_step = max(1, int(round(self.step_len_sec * fs)))

        if samples_per_win < 2:
            raise ValueError("Window is too short for the sampling frequency.")

        if explicit_state is not None:
            explicit_state = explicit_state.lower()

            if explicit_state not in ("preictal", "interictal"):
                raise ValueError(
                    "explicit_state must be 'preictal' or 'interictal'."
                )

        seizure_intervals = seizure_intervals or []

        for onset, offset in seizure_intervals:
            if (
                not np.isfinite(onset)
                or not np.isfinite(offset)
                or onset >= offset
            ):
                raise ValueError("Invalid seizure annotation interval.")

        segments = []
        total_samples = len(time_arr)
        curr_start_idx = 0

        while curr_start_idx + samples_per_win <= total_samples:

            curr_end_idx = curr_start_idx + samples_per_win

            t_start = float(time_arr[curr_start_idx])
            t_end = float(time_arr[curr_end_idx - 1])

            if explicit_state == "preictal":
                label, state_name = 1, "preictal"

            elif explicit_state == "interictal":
                label, state_name = 0, "interictal"

            else:
                label, state_name = self.label_window(
                    t_start,
                    t_end,
                    seizure_intervals
                )

            if not (exclude_non_training and label == -1):

                eeg_window = {
                    channel: np.asarray(values)[curr_start_idx:curr_end_idx]
                    for channel, values in eeg_signals.items()
                }

                ecg_window = (
                    np.asarray(ecg_signal)[curr_start_idx:curr_end_idx]
                    if ecg_signal is not None else None
                )

                segments.append(
                    WindowSegment(
                        start_time_sec=t_start,
                        end_time_sec=t_end,
                        eeg_window=eeg_window,
                        ecg_window=ecg_window,
                        label=label,
                        state_name=state_name
                    )
                )

            curr_start_idx += samples_per_step

        return segments
