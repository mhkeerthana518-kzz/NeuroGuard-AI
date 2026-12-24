"""
Real-time EEG/ECG Monitoring Session Manager, Sliding-Window ML Inference,
and False-Alarm Reduction Engine.
"""

import asyncio
import time
from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

import numpy as np

import config
from backend.preprocessing import Preprocessor
from backend.synchronization import SignalSynchronizer
from backend.feature_extraction import (
    detect_r_peaks,
    extract_eeg_window_features,
    extract_ecg_window_features,
)
from backend.eeg_model import EEGOnlyModel
from backend.multimodal_model import MultimodalModel
from api.recording_service import LazyRecordingReader
from api.schemas import FalseAlarmConfig


def _classify_risk(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.65):
        return "High Risk"
    if probability >= min(threshold, 0.35):
        return "Moderate Risk"
    return "Low Risk"


def _assess_eeg_quality(eeg_window: Dict[str, np.ndarray]) -> Dict[str, Any]:
    if not eeg_window:
        return {"score": 0.0, "status": "Unavailable", "detail": "No EEG channels"}

    channel_scores = []
    issues = []
    for ch, sig in eeg_window.items():
        arr = np.asarray(sig, dtype=float)
        if arr.size == 0:
            channel_scores.append(0.0)
            continue
        finite_ratio = float(np.mean(np.isfinite(arr)))
        if finite_ratio < 0.95:
            issues.append(f"{ch}: signal dropout")
            channel_scores.append(max(0.0, finite_ratio - 0.3))
            continue
        std = float(np.std(arr))
        peak = float(np.max(np.abs(arr)))
        if std < 0.05:
            issues.append(f"{ch}: flatline/low amplitude")
            channel_scores.append(0.25)
        elif peak > 600.0:
            issues.append(f"{ch}: high-amplitude motion artifact")
            channel_scores.append(0.40)
        else:
            channel_scores.append(0.95 if std < 120.0 else 0.72)

    score = round(float(np.mean(channel_scores)) if channel_scores else 0.0, 2)
    if score >= 0.75:
        status = "Good"
    elif score >= 0.45:
        status = "Fair"
    else:
        status = "Artifact"

    return {
        "score": score,
        "status": status,
        "detail": "; ".join(issues) if issues else "Clean cortical signal",
    }


def _assess_ecg_quality(ecg_window: Optional[np.ndarray], hr_bpm: float) -> Dict[str, Any]:
    if ecg_window is None or len(ecg_window) == 0:
        return {"score": 0.0, "status": "Unavailable", "detail": "No ECG channel"}

    arr = np.asarray(ecg_window, dtype=float)
    if float(np.mean(np.isfinite(arr))) < 0.95:
        return {"score": 0.2, "status": "Artifact", "detail": "ECG lead dropout"}

    std = float(np.std(arr))
    if std < 1e-4:
        return {"score": 0.2, "status": "Artifact", "detail": "ECG flatline"}

    if 35.0 <= hr_bpm <= 180.0:
        return {"score": 0.94, "status": "Good", "detail": "Clear QRS complexes detected"}
    if hr_bpm > 0:
        return {"score": 0.60, "status": "Fair", "detail": "Irregular beat interval"}
    return {"score": 0.50, "status": "Fair", "detail": "Insufficient R-peaks in window"}


class MonitoringSessionManager:
    """Manages active replay/live signal streaming, inference, and false-alarm reduction."""

    def __init__(self):
        self.eeg_model: Optional[EEGOnlyModel] = None
        self.multimodal_model: Optional[MultimodalModel] = None
        self.load_models()

        self.preprocessor = Preprocessor()
        self.synchronizer = SignalSynchronizer()

        self.fa_config = FalseAlarmConfig()

        self.active: bool = False
        self.paused: bool = False
        self.reader: Optional[LazyRecordingReader] = None
        self.recording_id: Optional[str] = None
        self.model_mode: str = "multimodal"
        self.effective_model_mode: str = "multimodal"
        self.fallback_reason: str = ""
        self.playback_speed: float = 1.0

        self.cursor_sample: int = 0
        self.chunk_duration_sec: float = 0.5
        self.window_sec: float = float(config.WINDOW_LENGTH_SEC)
        self.last_inference_cursor_sec: float = -1.0

        # Rolling signal buffers at recording sampling rate
        self.buffer_len_samples: int = 0
        self.eeg_buffer: Dict[str, deque] = {}
        self.ecg_buffer: deque = deque()
        self.time_buffer: deque = deque()

        # Latest telemetry snapshots
        self.latest_signals: Dict[str, Any] = self._empty_signals()
        self.latest_prediction: Dict[str, Any] = self._empty_prediction()

        # Alarm & False Alarm Reduction state
        self.consecutive_streak: int = 0
        self.last_confirmed_rec_sec: Optional[float] = None
        self.alarms_history: List[Dict[str, Any]] = []
        self.suppression_history: List[Dict[str, Any]] = []
        self.prediction_timeline: List[Dict[str, Any]] = []

        self.raw_alerts_count: int = 0
        self.confirmed_alerts_count: int = 0
        self.suppressed_alerts_count: int = 0
        self.elapsed_monitored_sec: float = 0.0

        self._stream_task: Optional[asyncio.Task] = None
        self._subscribers: List[asyncio.Queue] = []

    def load_models(self) -> None:
        try:
            self.eeg_model = (
                EEGOnlyModel.load() if config.EEG_MODEL_PATH.exists() else None
            )
        except Exception:
            self.eeg_model = None

        try:
            self.multimodal_model = (
                MultimodalModel.load() if config.MULTIMODAL_MODEL_PATH.exists() else None
            )
        except Exception:
            self.multimodal_model = None

    def _empty_signals(self) -> Dict[str, Any]:
        return {
            "active": False,
            "is_simulated": False,
            "timestamp_sec": 0.0,
            "sampling_frequency": 0.0,
            "eeg_channels": [],
            "eeg_waveforms": {},
            "eeg_amplitudes_uv": {},
            "eeg_signal_quality": {"score": 0.0, "status": "Inactive", "detail": "Monitoring stopped"},
            "has_ecg": False,
            "ecg_waveform": [],
            "ecg_heart_rate_bpm": None,
            "ecg_rr_interval_ms": None,
            "ecg_hrv_sdnn_ms": None,
            "ecg_hrv_rmssd_ms": None,
            "ecg_hrv_pnn50": None,
            "ecg_signal_quality": {"score": 0.0, "status": "Inactive", "detail": "Monitoring stopped"},
            "time_axis_sec": [],
        }

    def _empty_prediction(self) -> Dict[str, Any]:
        return {
            "active": False,
            "is_simulated": False,
            "timestamp_sec": 0.0,
            "requested_mode": self.model_mode,
            "effective_mode": self.effective_model_mode,
            "fallback_reason": "",
            "probability": 0.0,
            "eeg_only_probability": None,
            "multimodal_probability": None,
            "ecg_only_indicator": None,
            "risk_level": "Low Risk",
            "preictal_status": "Monitoring Inactive",
            "confidence": 0.0,
            "alarm_status": "None",
            "suppression_reason": "",
            "consecutive_high_risk_windows": 0,
            "required_consecutive_windows": self.fa_config.consecutive_windows,
            "threshold": self.fa_config.probability_threshold,
            "timeline": [],
        }

    def update_fa_config(self, new_cfg: FalseAlarmConfig) -> FalseAlarmConfig:
        self.fa_config = new_cfg
        self.latest_prediction["threshold"] = new_cfg.probability_threshold
        self.latest_prediction["required_consecutive_windows"] = new_cfg.consecutive_windows
        return self.fa_config

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": "online",
            "server_time_utc": datetime.now(timezone.utc).isoformat(),
            "monitoring_active": self.active,
            "paused": self.paused,
            "replay_mode": True,
            "is_simulated": self.reader.is_simulated if self.reader else False,
            "replay_label": (
                "SIMULATED DEMO REPLAY"
                if (self.reader and self.reader.is_simulated)
                else ("RECORDED CLINICAL EDF REPLAY (NOT LIVE PATIENT)" if self.reader else "STANDBY")
            ),
            "recording_id": self.recording_id,
            "dataset_name": self.reader.path.name if self.reader else None,
            "patient_id": self.reader.patient_id if self.reader else None,
            "recording_hash": self.reader.recording_hash if self.reader else None,
            "recording_duration_sec": round(self.reader.duration_sec, 2) if self.reader else 0.0,
            "current_timestamp_sec": round(self.cursor_sample / self.reader.fs, 2) if self.reader else 0.0,
            "model_mode": self.model_mode,
            "effective_model_mode": self.effective_model_mode,
            "playback_speed": self.playback_speed,
            "models_loaded": {
                "eeg_only": bool(self.eeg_model and self.eeg_model.is_trained),
                "multimodal": bool(self.multimodal_model and self.multimodal_model.is_trained),
            },
            "disclaimer": config.ACADEMIC_DISCLAIMER,
        }

    def get_false_alarm_statistics(self) -> Dict[str, Any]:
        monitored_hours = self.elapsed_monitored_sec / 3600.0
        # If elapsed time is > 0, compute real empirical rates from actual session alerts
        if monitored_hours > 1e-5:
            raw_far = round(self.raw_alerts_count / monitored_hours, 2)
            reduced_far = round(self.confirmed_alerts_count / monitored_hours, 2)
        else:
            raw_far = 0.0
            reduced_far = 0.0

        # Raw false/unconfirmed alerts = raw triggers minus confirmed alerts
        raw_unconfirmed = max(0, self.raw_alerts_count - self.confirmed_alerts_count)

        return {
            "config": self.fa_config.model_dump(),
            "session_active": self.active,
            "monitored_duration_sec": round(self.elapsed_monitored_sec, 1),
            "before_reduction": {
                "raw_model_alerts": self.raw_alerts_count,
                "false_or_unconfirmed_alerts": raw_unconfirmed,
                "false_alarms_per_hour": raw_far,
            },
            "after_reduction": {
                "confirmed_alerts": self.confirmed_alerts_count,
                "suppressed_alerts": self.suppressed_alerts_count,
                "false_alarms_per_hour": reduced_far,
            },
            "suppression_history": list(reversed(self.suppression_history[-50:])),
            "data_source": (
                "Live Replay Session Output"
                if self.elapsed_monitored_sec > 0
                else "No active monitoring telemetry yet"
            ),
        }

    async def start_monitoring(
        self,
        recording_id: str,
        model_mode: str = "multimodal",
        playback_speed: float = 1.0,
        start_offset_sec: float = 0.0,
    ) -> Dict[str, Any]:
        await self.stop_monitoring()

        reader = LazyRecordingReader(recording_id)
        self.reader = reader
        self.recording_id = recording_id
        self.model_mode = model_mode
        self.playback_speed = playback_speed

        if model_mode == "multimodal" and not reader.has_ecg:
            self.effective_model_mode = "eeg_only"
            self.fallback_reason = "ECG channel unavailable in recording; fallen back to EEG-only model."
        elif model_mode == "ecg_only" and not reader.has_ecg:
            self.effective_model_mode = "eeg_only"
            self.fallback_reason = "ECG channel unavailable; fallen back to EEG-only model."
        else:
            self.effective_model_mode = model_mode
            self.fallback_reason = ""

        # Keep 10 seconds of rolling buffer for display & 5s window inference
        self.buffer_len_samples = int(max(reader.fs * 10.0, reader.fs * self.window_sec))
        self.eeg_buffer = {ch: deque(maxlen=self.buffer_len_samples) for ch in reader.eeg_channels}
        self.ecg_buffer = deque(maxlen=self.buffer_len_samples)
        self.time_buffer = deque(maxlen=self.buffer_len_samples)

        start_sample = int(min(max(0.0, start_offset_sec), max(0.0, reader.duration_sec - 10.0)) * reader.fs)
        self.cursor_sample = start_sample
        self.last_inference_cursor_sec = -10.0

        # Reset session counters
        self.consecutive_streak = 0
        self.last_confirmed_rec_sec = None
        self.alarms_history = []
        self.suppression_history = []
        self.prediction_timeline = []
        self.raw_alerts_count = 0
        self.confirmed_alerts_count = 0
        self.suppressed_alerts_count = 0
        self.elapsed_monitored_sec = 0.0

        # Pre-fill initial 5.0 seconds so waveforms & first prediction appear immediately
        init_samples = min(int(reader.fs * self.window_sec), reader.total_samples - start_sample)
        if init_samples > 0:
            self._advance_chunk(init_samples)

        self.active = True
        self.paused = False
        self._stream_task = asyncio.create_task(self._run_loop())
        return self.get_status()

    async def stop_monitoring(self) -> Dict[str, Any]:
        self.active = False
        self.paused = False
        if self._stream_task is not None:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass
            self._stream_task = None

        if self.reader is not None:
            self.reader.close()
            self.reader = None

        self.latest_signals["active"] = False
        self.latest_prediction["active"] = False
        await self._broadcast({"type": "status", "data": self.get_status()})
        return self.get_status()

    def pause_monitoring(self) -> Dict[str, Any]:
        if self.active:
            self.paused = True
        return self.get_status()

    def resume_monitoring(self) -> Dict[str, Any]:
        if self.active:
            self.paused = False
        return self.get_status()

    def _advance_chunk(self, chunk_samples: int) -> None:
        if not self.reader:
            return
        start = self.cursor_sample
        stop = start + chunk_samples
        if start >= self.reader.total_samples:
            # Loop replay cleanly from 0
            start = 0
            stop = chunk_samples
            self.cursor_sample = 0
            self.last_inference_cursor_sec = -10.0

        stop = min(stop, self.reader.total_samples)
        eeg_slice, ecg_slice = self.reader.read_slice(start, stop)
        actual_len = len(next(iter(eeg_slice.values()))) if eeg_slice else 0
        if actual_len == 0:
            return

        times = (np.arange(start, start + actual_len, dtype=float)) / self.reader.fs
        self.time_buffer.extend(times.tolist())
        for ch, arr in eeg_slice.items():
            self.eeg_buffer[ch].extend(arr.tolist())
        if ecg_slice is not None:
            self.ecg_buffer.extend(ecg_slice.tolist())

        self.cursor_sample = start + actual_len
        chunk_sec = actual_len / self.reader.fs
        self.elapsed_monitored_sec += chunk_sec
        current_rec_sec = self.cursor_sample / self.reader.fs

        # Downsample display traces to ~128 Hz for crisp, fast UI rendering
        stride = max(1, int(round(self.reader.fs / 128.0)))
        t_arr = np.asarray(self.time_buffer, dtype=float)
        disp_time = [round(float(x), 4) for x in t_arr[::stride]]

        eeg_waves = {}
        eeg_amps = {}
        for ch in self.reader.eeg_channels:
            ch_arr = np.asarray(self.eeg_buffer[ch], dtype=float)
            eeg_waves[ch] = [round(float(v), 2) for v in ch_arr[::stride]]
            recent = ch_arr[-int(min(len(ch_arr), self.reader.fs * 2)):]
            eeg_amps[ch] = round(float(np.ptp(recent)), 2) if len(recent) > 1 else 0.0

        ecg_wave: List[float] = []
        if self.reader.has_ecg and len(self.ecg_buffer) > 0:
            ecg_arr = np.asarray(self.ecg_buffer, dtype=float)
            ecg_wave = [round(float(v), 4) for v in ecg_arr[::stride]]

        # Run sliding-window inference every 2.5s (or on first full 5.0s buffer)
        win_samples = int(round(self.window_sec * self.reader.fs))
        if (
            len(self.time_buffer) >= win_samples
            and (
                self.last_inference_cursor_sec < 0
                or (current_rec_sec - self.last_inference_cursor_sec) >= config.WINDOW_STEP_SEC
                or current_rec_sec < self.last_inference_cursor_sec
            )
        ):
            self.last_inference_cursor_sec = current_rec_sec
            self._run_window_inference(win_samples, current_rec_sec)

        # Update latest_signals preserving computed HR/HRV/quality
        self.latest_signals.update({
            "active": True,
            "is_simulated": self.reader.is_simulated,
            "timestamp_sec": round(current_rec_sec, 2),
            "sampling_frequency": self.reader.fs,
            "eeg_channels": self.reader.eeg_channels,
            "eeg_waveforms": eeg_waves,
            "eeg_amplitudes_uv": eeg_amps,
            "has_ecg": self.reader.has_ecg,
            "ecg_waveform": ecg_wave,
            "time_axis_sec": disp_time,
        })

    def _run_window_inference(self, win_samples: int, current_rec_sec: float) -> None:
        if not self.reader:
            return
        fs = self.reader.fs
        eeg_win_raw = {
            ch: np.asarray(list(self.eeg_buffer[ch])[-win_samples:], dtype=float)
            for ch in self.reader.eeg_channels
        }
        ecg_win_raw = (
            np.asarray(list(self.ecg_buffer)[-win_samples:], dtype=float)
            if self.reader.has_ecg and len(self.ecg_buffer) >= win_samples
            else None
        )

        # Signal quality assessment
        eeg_quality = _assess_eeg_quality(eeg_win_raw)

        # Preprocess & synchronize using existing backend modules
        filt_eeg, filt_ecg = self.preprocessor.process_recording(
            eeg_win_raw, ecg_win_raw, fs_eeg=fs, fs_ecg=fs, normalize=False
        )
        _, synced_eeg, synced_ecg, common_fs = self.synchronizer.synchronize_streams(
            filt_eeg, filt_ecg, fs_eeg=fs, fs_ecg=fs
        )

        # Feature extraction via existing backend
        eeg_feats, _ = extract_eeg_window_features(synced_eeg, common_fs)
        ecg_feats, ecg_names = extract_ecg_window_features(synced_ecg, common_fs)

        ecg_map = dict(zip(ecg_names, ecg_feats.tolist()))
        hr_bpm = round(float(ecg_map.get("ECG_heart_rate_bpm", 0.0)), 1)
        rr_ms = round(float(ecg_map.get("ECG_mean_rr_ms", 0.0)), 1)
        sdnn_ms = round(float(ecg_map.get("ECG_sdnn_ms", 0.0)), 1)
        rmssd_ms = round(float(ecg_map.get("ECG_rmssd_ms", 0.0)), 1)
        pnn50 = round(float(ecg_map.get("ECG_pnn50", 0.0)), 1)

        # Fallback R-peak HR on wider 10s ECG buffer if 5s window has <3 R-peaks
        if hr_bpm == 0.0 and self.reader.has_ecg and len(self.ecg_buffer) > int(fs * 3):
            wider_ecg = np.asarray(self.ecg_buffer, dtype=float)
            _, wider_filt_ecg = self.preprocessor.process_recording(
                {ch: np.asarray(self.eeg_buffer[ch], dtype=float) for ch in self.reader.eeg_channels},
                wider_ecg,
                fs_eeg=fs,
                fs_ecg=fs,
                normalize=False,
            )
            if wider_filt_ecg is not None:
                wider_feats, _ = extract_ecg_window_features(wider_filt_ecg, fs)
                w_map = dict(zip(ecg_names, wider_feats.tolist()))
                hr_bpm = round(float(w_map.get("ECG_heart_rate_bpm", 0.0)), 1)
                rr_ms = round(float(w_map.get("ECG_mean_rr_ms", 0.0)), 1)
                sdnn_ms = round(float(w_map.get("ECG_sdnn_ms", 0.0)), 1)
                rmssd_ms = round(float(w_map.get("ECG_rmssd_ms", 0.0)), 1)
                pnn50 = round(float(w_map.get("ECG_pnn50", 0.0)), 1)

        ecg_quality = _assess_ecg_quality(synced_ecg, hr_bpm)

        self.latest_signals["eeg_signal_quality"] = eeg_quality
        self.latest_signals["ecg_heart_rate_bpm"] = hr_bpm if hr_bpm > 0 else None
        self.latest_signals["ecg_rr_interval_ms"] = rr_ms if rr_ms > 0 else None
        self.latest_signals["ecg_hrv_sdnn_ms"] = sdnn_ms if sdnn_ms > 0 else None
        self.latest_signals["ecg_hrv_rmssd_ms"] = rmssd_ms if rmssd_ms > 0 else None
        self.latest_signals["ecg_hrv_pnn50"] = pnn50 if hr_bpm > 0 else None
        self.latest_signals["ecg_signal_quality"] = ecg_quality

        # ML Inference
        eeg_prob: Optional[float] = None
        multi_prob: Optional[float] = None
        ecg_indicator: Optional[float] = None

        if self.eeg_model and self.eeg_model.is_trained:
            eeg_prob = round(float(self.eeg_model.predict_proba(eeg_feats.reshape(1, -1))[0]), 4)

        if self.multimodal_model and self.multimodal_model.is_trained and synced_ecg is not None:
            multi_vec = np.concatenate([eeg_feats, ecg_feats]).reshape(1, -1)
            multi_prob = round(float(self.multimodal_model.predict_proba(multi_vec)[0]), 4)

        if synced_ecg is not None and hr_bpm > 0:
            # Autonomic cardiac arousal score derived strictly from measured HR & RMSSD
            hr_term = np.clip((hr_bpm - 74.0) / 30.0, 0.0, 1.0)
            hrv_term = np.clip((42.0 - rmssd_ms) / 35.0, 0.0, 1.0) if rmssd_ms > 0 else 0.35
            ecg_indicator = round(float(0.6 * hr_term + 0.4 * hrv_term), 4)

        if self.effective_model_mode == "multimodal" and multi_prob is not None:
            active_prob = multi_prob
        elif self.effective_model_mode == "ecg_only" and ecg_indicator is not None:
            active_prob = ecg_indicator
        elif eeg_prob is not None:
            active_prob = eeg_prob
        else:
            active_prob = 0.0

        threshold = self.fa_config.probability_threshold
        risk_level = _classify_risk(active_prob, threshold)
        raw_triggered = active_prob >= threshold

        # False-Alarm Reduction Decision Logic
        alarm_status = "None"
        suppression_reason = ""
        quality_ok = (
            eeg_quality["score"] >= self.fa_config.min_quality_score
            and (not self.reader.has_ecg or ecg_quality["score"] >= self.fa_config.min_quality_score)
        )

        if raw_triggered:
            self.raw_alerts_count += 1
            if self.fa_config.signal_quality_check and not quality_ok:
                alarm_status = "Suppressed"
                suppression_reason = (
                    f"Signal quality gate ({eeg_quality['status']} / {ecg_quality['score']:.2f} < "
                    f"{self.fa_config.min_quality_score:.2f})"
                )
                self.consecutive_streak = 0
                self.suppressed_alerts_count += 1
            else:
                self.consecutive_streak += 1
                if self.consecutive_streak < self.fa_config.consecutive_windows:
                    alarm_status = "Suppressed"
                    suppression_reason = (
                        f"Awaiting consecutive confirmation "
                        f"({self.consecutive_streak}/{self.fa_config.consecutive_windows} windows)"
                    )
                    self.suppressed_alerts_count += 1
                elif (
                    self.last_confirmed_rec_sec is not None
                    and (current_rec_sec - self.last_confirmed_rec_sec) < self.fa_config.cooldown_sec
                ):
                    remaining = int(
                        max(0.0, self.fa_config.cooldown_sec - (current_rec_sec - self.last_confirmed_rec_sec))
                    )
                    alarm_status = "Suppressed"
                    suppression_reason = f"Refractory cooldown active ({remaining}s remaining)"
                    self.suppressed_alerts_count += 1
                else:
                    alarm_status = "Confirmed"
                    self.last_confirmed_rec_sec = current_rec_sec
                    self.confirmed_alerts_count += 1

            event_record = {
                "id": f"ALM-{len(self.alarms_history) + 1:04d}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "recording_time_sec": round(current_rec_sec, 2),
                "probability": active_prob,
                "risk_level": risk_level,
                "model_mode": self.effective_model_mode,
                "alarm_status": alarm_status,
                "suppression_reason": suppression_reason,
                "is_simulated": self.reader.is_simulated,
            }
            self.alarms_history.append(event_record)
            if alarm_status == "Suppressed":
                self.suppression_history.append(event_record)
        else:
            self.consecutive_streak = 0

        preictal_status = (
            "Elevated Preictal Pattern Confirmed"
            if alarm_status == "Confirmed"
            else ("Transient Threshold Crossing (Suppressed)" if alarm_status == "Suppressed" else "Interictal Baseline")
        )
        confidence = round(
            float(active_prob if raw_triggered else (1.0 - active_prob)), 4
        )

        point = {
            "timestamp_sec": round(current_rec_sec, 2),
            "probability": active_prob,
            "eeg_only_probability": eeg_prob,
            "multimodal_probability": multi_prob,
            "threshold": threshold,
            "alarm_status": alarm_status,
        }
        self.prediction_timeline.append(point)
        if len(self.prediction_timeline) > 240:
            self.prediction_timeline = self.prediction_timeline[-240:]

        self.latest_prediction = {
            "active": True,
            "is_simulated": self.reader.is_simulated,
            "timestamp_sec": round(current_rec_sec, 2),
            "requested_mode": self.model_mode,
            "effective_mode": self.effective_model_mode,
            "fallback_reason": self.fallback_reason,
            "probability": active_prob,
            "eeg_only_probability": eeg_prob,
            "multimodal_probability": multi_prob,
            "ecg_only_indicator": ecg_indicator,
            "risk_level": risk_level,
            "preictal_status": preictal_status,
            "confidence": confidence,
            "alarm_status": alarm_status,
            "suppression_reason": suppression_reason,
            "consecutive_high_risk_windows": self.consecutive_streak,
            "required_consecutive_windows": self.fa_config.consecutive_windows,
            "threshold": threshold,
            "timeline": self.prediction_timeline,
        }

    async def _run_loop(self) -> None:
        try:
            while self.active and self.reader is not None:
                if not self.paused:
                    chunk_samples = max(1, int(round(self.chunk_duration_sec * self.reader.fs)))
                    self._advance_chunk(chunk_samples)
                    payload = {
                        "type": "telemetry",
                        "status": self.get_status(),
                        "signals": self.latest_signals,
                        "prediction": self.latest_prediction,
                        "false_alarm": self.get_false_alarm_statistics(),
                        "alarms": list(reversed(self.alarms_history[-30:])),
                    }
                    await self._broadcast(payload)

                sleep_time = max(0.1, self.chunk_duration_sec / max(0.25, self.playback_speed))
                await asyncio.sleep(sleep_time)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._broadcast({"type": "error", "message": str(exc)})
            self.active = False

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=10)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    async def _broadcast(self, message: Dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                pass
