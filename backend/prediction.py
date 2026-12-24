
"""
NeuroGuard AI - Prediction Pipeline Module
End-to-end inference for EEG-only and EEG + ECG.
"""

import time
import numpy as np
from typing import Tuple, Optional, List

import config

from backend.data_loader import RecordingData
from backend.preprocessing import Preprocessor
from backend.synchronization import SignalSynchronizer
from backend.segmentation import SignalSegmenter
from backend.feature_extraction import extract_features_from_segments
from backend.eeg_model import EEGOnlyModel
from backend.multimodal_model import MultimodalModel
from backend.evaluation import calculate_prediction_lead_time


STATUS_POSSIBLE_PREICTAL = "Possible pre-seizure pattern"
STATUS_NO_PREDICTION = "No prediction detected"
STATUS_INSUFFICIENT_DATA = "Insufficient data"


def debug(message):
    """Print prediction progress in the VS Code terminal."""
    print(f"[NeuroGuard] {message}", flush=True)


class PredictionResult:
    """Stores the result of a prediction run."""

    def __init__(
        self,
        is_success: bool,
        error_message: str = "",
        status_label: str = STATUS_INSUFFICIENT_DATA,
        model_mode: str = "multimodal",
        requested_mode: str = "multimodal",
        timestamps_sec: Optional[np.ndarray] = None,
        probabilities: Optional[np.ndarray] = None,
        raw_predictions: Optional[np.ndarray] = None,
        smoothed_alarms: Optional[np.ndarray] = None,
        lead_time_min: Optional[float] = None,
        seizure_onset_sec: Optional[float] = None,
        eeg_channels_used: Optional[List[str]] = None,
        has_ecg: bool = False,
        is_simulated: bool = False,
        fallback_reason: str = ""
    ):
        self.is_success = is_success
        self.error_message = error_message
        self.status_label = status_label
        self.model_mode = model_mode
        self.requested_mode = requested_mode
        self.timestamps_sec = (
            timestamps_sec if timestamps_sec is not None else np.array([])
        )
        self.timestamps_min = self.timestamps_sec / 60.0
        self.probabilities = (
            probabilities if probabilities is not None else np.array([])
        )
        self.raw_predictions = (
            raw_predictions if raw_predictions is not None else np.array([])
        )
        self.smoothed_alarms = (
            smoothed_alarms if smoothed_alarms is not None else np.array([])
        )
        self.lead_time_min = lead_time_min
        self.seizure_onset_sec = seizure_onset_sec
        self.eeg_channels_used = (
            eeg_channels_used if eeg_channels_used is not None else []
        )
        self.has_ecg = has_ecg
        self.is_simulated = is_simulated
        self.fallback_reason = fallback_reason

    @property
    def total_windows(self):
        return len(self.probabilities)

    @property
    def alarm_count(self):
        if len(self.smoothed_alarms) == 0:
            return 0
        alarms = np.asarray(self.smoothed_alarms).astype(bool)
        starts = alarms & ~np.concatenate(([False], alarms[:-1]))
        return int(np.sum(starts))

    @property
    def max_risk(self):
        return float(np.max(self.probabilities)) if self.total_windows else 0.0

    @property
    def mean_risk(self):
        return float(np.mean(self.probabilities)) if self.total_windows else 0.0

    @property
    def confidence_score(self):
        if self.total_windows == 0:
            return 0.0
        if np.any(self.smoothed_alarms == 1):
            scores = self.probabilities[self.smoothed_alarms == 1]
            return float(np.mean(scores))
        return float(1.0 - np.mean(self.probabilities))

    @property
    def earliest_alarm_sec(self):
        indices = np.where(self.smoothed_alarms == 1)[0]
        if len(indices) == 0:
            return None
        return float(self.timestamps_sec[indices[0]])


class PredictionEngine:
    """Coordinates the complete prediction pipeline."""

    def __init__(
        self,
        eeg_model: Optional[EEGOnlyModel] = None,
        multimodal_model: Optional[MultimodalModel] = None,
        threshold: float = config.DECISION_THRESHOLD,
        persistence_windows: int = config.ALARM_PERSISTENCE_WINDOWS
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0 and 1.")
        if persistence_windows < 1:
            raise ValueError("Persistence windows must be at least 1.")

        self.eeg_model = eeg_model
        self.multimodal_model = multimodal_model
        self.threshold = threshold
        self.persistence_windows = persistence_windows

        self.preprocessor = Preprocessor()
        self.synchronizer = SignalSynchronizer()
        self.segmenter = SignalSegmenter()

    def run_prediction(
        self,
        recording: RecordingData,
        preferred_model: str = "multimodal",
        seizure_onset_sec: Optional[float] = None,
        allow_fallback: bool = True
    ) -> PredictionResult:

        debug("Prediction started")
        started = time.time()

        if preferred_model not in ("multimodal", "eeg_only"):
            return PredictionResult(
                False, error_message="Invalid model selection.",
                requested_mode=preferred_model
            )

        if recording is None or not recording.has_eeg:
            return PredictionResult(
                False, error_message="No valid EEG channels found.",
                requested_mode=preferred_model,
                is_simulated=recording.is_simulated if recording else False
            )

        if recording.duration_sec < config.WINDOW_LENGTH_SEC:
            return PredictionResult(
                False,
                error_message="Recording is shorter than the minimum window length.",
                requested_mode=preferred_model,
                is_simulated=recording.is_simulated
            )

        debug(
            f"Recording: {recording.duration_sec:.1f}s, "
            f"EEG channels: {len(recording.eeg_signals)}, "
            f"ECG available: {recording.has_ecg}"
        )

        if preferred_model == "multimodal" and not recording.has_ecg:
            if not allow_fallback:
                return PredictionResult(
                    False,
                    error_message="ECG channel is required for multimodal prediction.",
                    requested_mode=preferred_model,
                    is_simulated=recording.is_simulated
                )
            effective_mode = "eeg_only"
            fallback_reason = (
                "ECG unavailable. Prediction performed using EEG-only model."
            )
        else:
            effective_mode = preferred_model
            fallback_reason = ""

        model = (
            self.multimodal_model
            if effective_mode == "multimodal"
            else self.eeg_model
        )

        if model is None or not model.is_trained:
            return PredictionResult(
                False,
                error_message="Selected model is not loaded or trained.",
                model_mode=effective_mode,
                requested_mode=preferred_model,
                is_simulated=recording.is_simulated,
                fallback_reason=fallback_reason
            )

        try:
            # 1. Preprocessing
            debug("Stage 1: Preprocessing started")
            stage = time.time()

            filt_eeg, filt_ecg = self.preprocessor.process_recording(
                recording.eeg_signals,
                recording.ecg_signal,
                fs_eeg=recording.fs_eeg,
                fs_ecg=recording.fs_ecg,
                normalize=False
            )

            debug(f"Stage 1 completed in {time.time() - stage:.1f}s")

            # 2. Synchronization
            debug("Stage 2: Synchronization started")
            stage = time.time()

            time_synced, synced_eeg, synced_ecg, common_fs = (
                self.synchronizer.synchronize_streams(
                    filt_eeg,
                    filt_ecg,
                    recording.fs_eeg,
                    recording.fs_ecg
                )
            )

            debug(f"Stage 2 completed in {time.time() - stage:.1f}s")

            # 3. Segmentation
            debug("Stage 3: Segmentation started")
            stage = time.time()

            seizure_intervals = []
            if seizure_onset_sec is not None:
                seizure_intervals = [
                    (seizure_onset_sec, seizure_onset_sec + 60.0)
                ]

            segments = self.segmenter.segment_recording(
                time_synced,
                synced_eeg,
                synced_ecg,
                common_fs,
                seizure_intervals=seizure_intervals,
                exclude_non_training=False
            )

            debug(
                f"Stage 3 completed in {time.time() - stage:.1f}s; "
                f"{len(segments)} windows"
            )

            if len(segments) == 0:
                return PredictionResult(
                    False,
                    error_message="Segmentation resulted in zero valid epochs.",
                    model_mode=effective_mode,
                    requested_mode=preferred_mode,
                    is_simulated=recording.is_simulated
                )

            # 4. Feature extraction
            debug("Stage 4: Feature extraction started")
            stage = time.time()

            X_eeg, X_multi, _, _, _, timestamps = (
                extract_features_from_segments(segments, common_fs)
            )

            debug(
                f"Stage 4 completed in {time.time() - stage:.1f}s; "
                f"{len(X_multi)} feature rows"
            )

            # 5. Model prediction
            debug("Stage 5: Model prediction started")
            stage = time.time()

            if effective_mode == "multimodal":
                probs = self.multimodal_model.predict_proba(X_multi)
            else:
                probs = self.eeg_model.predict_proba(X_eeg)

            probs = np.asarray(probs).reshape(-1)

            debug(f"Stage 5 completed in {time.time() - stage:.1f}s")

            if len(probs) != len(timestamps):
                raise ValueError("Prediction count does not match timestamp count.")

            if not np.all(np.isfinite(probs)):
                raise ValueError("Model returned invalid prediction scores.")

            raw_preds = (probs >= self.threshold).astype(int)

            # 6. Temporal smoothing
            smoothed_alarms = np.zeros_like(raw_preds)
            streak = 0

            for i, (timestamp, prediction) in enumerate(
                zip(timestamps, raw_preds)
            ):
                if (
                    seizure_onset_sec is not None
                    and timestamp >= seizure_onset_sec
                ):
                    streak = 0
                    continue

                if prediction == 1:
                    streak += 1
                    if streak >= self.persistence_windows:
                        smoothed_alarms[i] = 1
                else:
                    streak = 0

            # 7. Lead time
            lead_time = None
            if seizure_onset_sec is not None:
                lead_time = calculate_prediction_lead_time(
                    timestamps, smoothed_alarms, seizure_onset_sec
                )

            status = (
                STATUS_POSSIBLE_PREICTAL
                if np.any(smoothed_alarms)
                else STATUS_NO_PREDICTION
            )

            debug(
                f"Prediction finished in {time.time() - started:.1f}s"
            )

            return PredictionResult(
                is_success=True,
                status_label=status,
                model_mode=effective_mode,
                requested_mode=preferred_model,
                timestamps_sec=timestamps,
                probabilities=probs,
                raw_predictions=raw_preds,
                smoothed_alarms=smoothed_alarms,
                lead_time_min=lead_time,
                seizure_onset_sec=seizure_onset_sec,
                eeg_channels_used=list(synced_eeg.keys()),
                has_ecg=(synced_ecg is not None),
                is_simulated=recording.is_simulated,
                fallback_reason=fallback_reason
            )

        except Exception as e:
            debug(f"Prediction failed: {e}")
            return PredictionResult(
                False,
                error_message=f"Inference pipeline failed: {str(e)}",
                model_mode=effective_mode,
                requested_mode=preferred_model,
                is_simulated=recording.is_simulated,
                fallback_reason=fallback_reason
            )

    def compare_models_on_recording(
        self,
        recording: RecordingData,
        seizure_onset_sec: Optional[float] = None
    ) -> Tuple[PredictionResult, PredictionResult]:

        res_eeg = self.run_prediction(
            recording,
            preferred_model="eeg_only",
            seizure_onset_sec=seizure_onset_sec,
            allow_fallback=False
        )

        res_multi = self.run_prediction(
            recording,
            preferred_model="multimodal",
            seizure_onset_sec=seizure_onset_sec,
            allow_fallback=False
        )

        return res_eeg, res_multi
