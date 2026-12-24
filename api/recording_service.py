"""
Recording discovery, fast metadata inspection, upload validation, and chunked signal reading.
Integrates directly with backend/data_loader.py while supporting lazy slice-reading for large EDF files.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

import config
from backend.data_loader import (
    SELECTED_EEG_CHANNELS,
    _anonymize_identifier,
    _normalize_channel_name,
    identify_channel_type,
    load_recording,
)
from api.schemas import RecordingMetadata


UPLOADS_DIR = config.DATA_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _inspect_csv_fast(path: Path, source_type: str) -> RecordingMetadata:
    is_simulated = (
        source_type == "sample_simulated"
        or path.parent.resolve() == config.SAMPLE_DATA_DIR.resolve()
        or path.name.lower().startswith("sample_")
    )
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)

    try:
        preview = pd.read_csv(path, nrows=10)
        cols = [str(c).strip() for c in preview.columns]
        time_col = next(
            (c for c in cols if c.lower() in ["time", "time_sec", "timestamp", "t"]),
            None,
        )

        # Estimate sampling rate & duration quickly
        fs = float(config.DEFAULT_EEG_SAMPLING_RATE)
        if time_col and len(preview) >= 2:
            t_vals = pd.to_numeric(preview[time_col], errors="coerce").dropna().to_numpy()
            if len(t_vals) >= 2:
                dt = float(np.median(np.diff(t_vals)))
                if dt > 0:
                    fs = round(1.0 / dt, 2)

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            row_count = max(0, sum(1 for _ in f) - 1)
        duration_sec = round(row_count / fs, 2) if fs > 0 else 0.0

        found_eeg = []
        has_ecg = False
        all_channels = []
        for col in cols:
            if col == time_col:
                continue
            all_channels.append(col)
            ctype = identify_channel_type(col)
            if ctype == "eeg":
                norm = _normalize_channel_name(col)
                if norm in SELECTED_EEG_CHANNELS and f"EEG_{norm}" not in found_eeg:
                    found_eeg.append(f"EEG_{norm}")
            elif ctype == "ecg":
                has_ecg = True

        missing = [ch for ch in SELECTED_EEG_CHANNELS if f"EEG_{ch}" not in found_eeg]
        if missing:
            status = "warning" if found_eeg else "invalid"
            msg = f"Missing required EEG channels: {', '.join(missing)}"
        else:
            status = "valid"
            msg = (
                "Validated EEG + ECG multimodal CSV"
                if has_ecg
                else "Validated EEG-only CSV (no ECG channel detected)"
            )

        annotations: List[Dict[str, Any]] = []
        if is_simulated and "preictal" in path.name.lower():
            annotations.append({
                "onset": round(duration_sec + 180.0, 2),
                "duration": 60.0,
                "description": "Synthetic demonstration preictal window",
            })

        rec_id = f"{source_type}:{path.name}"
        return RecordingMetadata(
            id=rec_id,
            filename=path.name,
            source_type=source_type,
            is_simulated=is_simulated,
            format="CSV",
            patient_id=_anonymize_identifier(path.stem, "SUBJ"),
            recording_id_hash=_anonymize_identifier(path.name, "REC"),
            sampling_frequency=fs,
            ecg_sampling_frequency=fs if has_ecg else None,
            duration_sec=duration_sec,
            channel_count=len(all_channels),
            eeg_channels=[f"EEG_{ch}" for ch in SELECTED_EEG_CHANNELS if f"EEG_{ch}" in found_eeg],
            all_channels=all_channels,
            has_ecg=has_ecg,
            paired_modalities=(len(missing) == 0 and has_ecg),
            validation_status=status,
            validation_message=msg,
            annotations=annotations,
            file_size_mb=size_mb,
        )
    except Exception as exc:
        return RecordingMetadata(
            id=f"{source_type}:{path.name}",
            filename=path.name,
            source_type=source_type,
            is_simulated=is_simulated,
            format="CSV",
            patient_id=_anonymize_identifier(path.stem, "SUBJ"),
            recording_id_hash=_anonymize_identifier(path.name, "REC"),
            sampling_frequency=0.0,
            ecg_sampling_frequency=None,
            duration_sec=0.0,
            channel_count=0,
            eeg_channels=[],
            all_channels=[],
            has_ecg=False,
            paired_modalities=False,
            validation_status="invalid",
            validation_message=f"Validation error: {exc}",
            annotations=[],
            file_size_mb=size_mb,
        )


def _inspect_edf_fast(path: Path, source_type: str) -> RecordingMetadata:
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    try:
        import mne

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw = mne.io.read_raw_edf(str(path), preload=False, verbose=False)

        fs = float(raw.info["sfreq"])
        duration_sec = round(float(raw.n_times) / fs, 2) if fs > 0 else 0.0

        found_eeg = set()
        has_ecg = False
        for ch in raw.ch_names:
            ctype = identify_channel_type(ch)
            if ctype == "eeg":
                norm = _normalize_channel_name(ch)
                if norm in SELECTED_EEG_CHANNELS:
                    found_eeg.add(norm)
            elif ctype == "ecg":
                has_ecg = True

        ordered_eeg = [f"EEG_{ch}" for ch in SELECTED_EEG_CHANNELS if ch in found_eeg]
        missing = [ch for ch in SELECTED_EEG_CHANNELS if ch not in found_eeg]

        if missing:
            status = "warning" if ordered_eeg else "invalid"
            msg = f"Missing required EEG channels: {', '.join(missing)}"
        else:
            status = "valid"
            msg = (
                "Validated EEG + ECG multimodal EDF"
                if has_ecg
                else "Validated EEG-only EDF (no ECG channel detected)"
            )

        annotations = [
            {
                "onset": round(float(ann["onset"]), 2),
                "duration": round(float(ann["duration"]), 2),
                "description": str(ann["description"]),
            }
            for ann in raw.annotations
        ]

        subject_info = raw.info.get("subject_info") or {}
        subject_id = subject_info.get("his_id") or subject_info.get("id") or path.stem

        return RecordingMetadata(
            id=f"{source_type}:{path.name}",
            filename=path.name,
            source_type=source_type,
            is_simulated=False,
            format="EDF",
            patient_id=_anonymize_identifier(str(subject_id), "SUBJ"),
            recording_id_hash=_anonymize_identifier(path.name, "REC"),
            sampling_frequency=fs,
            ecg_sampling_frequency=fs if has_ecg else None,
            duration_sec=duration_sec,
            channel_count=len(raw.ch_names),
            eeg_channels=ordered_eeg,
            all_channels=list(raw.ch_names),
            has_ecg=has_ecg,
            paired_modalities=(len(missing) == 0 and has_ecg),
            validation_status=status,
            validation_message=msg,
            annotations=annotations,
            file_size_mb=size_mb,
        )
    except Exception as exc:
        return RecordingMetadata(
            id=f"{source_type}:{path.name}",
            filename=path.name,
            source_type=source_type,
            is_simulated=False,
            format="EDF",
            patient_id=_anonymize_identifier(path.stem, "SUBJ"),
            recording_id_hash=_anonymize_identifier(path.name, "REC"),
            sampling_frequency=0.0,
            ecg_sampling_frequency=None,
            duration_sec=0.0,
            channel_count=0,
            eeg_channels=[],
            all_channels=[],
            has_ecg=False,
            paired_modalities=False,
            validation_status="invalid",
            validation_message=f"EDF inspection error: {exc}",
            annotations=[],
            file_size_mb=size_mb,
        )


def list_all_recordings() -> List[RecordingMetadata]:
    """Discovers all sample, clinical raw, and uploaded recordings with fast header inspection."""
    items: List[RecordingMetadata] = []
    sources = [
        (config.SAMPLE_DATA_DIR, "sample_simulated"),
        (UPLOADS_DIR, "uploaded"),
        (config.RAW_DATA_DIR, "clinical_edf"),
    ]

    for directory, source_type in sources:
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.name.startswith("."):
                continue
            ext = path.suffix.lower()
            if ext == ".csv":
                items.append(_inspect_csv_fast(path, source_type))
            elif ext == ".edf":
                items.append(_inspect_edf_fast(path, source_type))

    return items


def resolve_recording_path(recording_id: str) -> Tuple[Path, str]:
    """Resolves a recording_id (e.g. 'sample_simulated:sample_preictal_recording.csv') to its file path."""
    if ":" in recording_id:
        source_type, filename = recording_id.split(":", 1)
    else:
        source_type, filename = "", recording_id

    safe_name = Path(filename).name
    dir_map = {
        "sample_simulated": config.SAMPLE_DATA_DIR,
        "uploaded": UPLOADS_DIR,
        "clinical_edf": config.RAW_DATA_DIR,
    }

    if source_type in dir_map:
        candidate = dir_map[source_type] / safe_name
        if candidate.is_file():
            return candidate, source_type

    for stype, directory in dir_map.items():
        candidate = directory / safe_name
        if candidate.is_file():
            return candidate, stype

    raise FileNotFoundError(f"Recording not found: {recording_id}")


class LazyRecordingReader:
    """
    Provides uniform chunked access to EEG (F3, F4, C3, C4) and optional ECG signals
    from both CSV and large EDF files without loading entire multi-hundred-MB EDFs into RAM.
    """

    def __init__(self, recording_id: str):
        self.recording_id = recording_id
        self.path, self.source_type = resolve_recording_path(recording_id)
        self.ext = self.path.suffix.lower()
        self.is_simulated = (
            self.source_type == "sample_simulated"
            or self.path.name.lower().startswith("sample_")
        )

        self.eeg_channels: List[str] = []
        self.has_ecg: bool = False
        self.fs: float = float(config.DEFAULT_EEG_SAMPLING_RATE)
        self.total_samples: int = 0
        self.duration_sec: float = 0.0
        self.patient_id: str = _anonymize_identifier(self.path.stem, "SUBJ")
        self.recording_hash: str = _anonymize_identifier(self.path.name, "REC")
        self.annotations: List[Dict[str, Any]] = []

        self._raw = None
        self._eeg_pick_map: Dict[str, int] = {}
        self._ecg_pick_idx: Optional[int] = None
        self._csv_eeg: Dict[str, np.ndarray] = {}
        self._csv_ecg: Optional[np.ndarray] = None

        self._initialize()

    def _initialize(self) -> None:
        if self.ext == ".csv":
            rec = load_recording(str(self.path))
            self.fs = float(rec.fs_eeg)
            self.total_samples = int(rec.n_samples)
            self.duration_sec = float(rec.duration_sec)
            self.eeg_channels = list(rec.eeg_signals.keys())
            self.has_ecg = rec.has_ecg
            self.patient_id = rec.anonymized_patient_id
            self.recording_hash = rec.recording_id
            self.annotations = rec.annotations
            self._csv_eeg = rec.eeg_signals
            self._csv_ecg = rec.ecg_signal
        elif self.ext == ".edf":
            import mne

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                raw = mne.io.read_raw_edf(str(self.path), preload=False, verbose=False)

            self._raw = raw
            self.fs = float(raw.info["sfreq"])
            self.total_samples = int(raw.n_times)
            self.duration_sec = float(self.total_samples / self.fs) if self.fs > 0 else 0.0

            found_picks: Dict[str, int] = {}
            ecg_idx: Optional[int] = None
            for idx, ch in enumerate(raw.ch_names):
                ctype = identify_channel_type(ch)
                if ctype == "eeg":
                    norm = _normalize_channel_name(ch)
                    if norm in SELECTED_EEG_CHANNELS and norm not in found_picks:
                        found_picks[norm] = idx
                elif ctype == "ecg" and ecg_idx is None:
                    ecg_idx = idx

            missing = [ch for ch in SELECTED_EEG_CHANNELS if ch not in found_picks]
            if missing:
                raise ValueError(f"EDF is missing required EEG channels: {', '.join(missing)}")

            self._eeg_pick_map = {f"EEG_{ch}": found_picks[ch] for ch in SELECTED_EEG_CHANNELS}
            self.eeg_channels = list(self._eeg_pick_map.keys())
            self._ecg_pick_idx = ecg_idx
            self.has_ecg = ecg_idx is not None

            subject_info = raw.info.get("subject_info") or {}
            subject_id = subject_info.get("his_id") or subject_info.get("id") or self.path.stem
            self.patient_id = _anonymize_identifier(str(subject_id), "SUBJ")
            self.recording_hash = _anonymize_identifier(self.path.name, "REC")
            self.annotations = [
                {
                    "onset": float(ann["onset"]),
                    "duration": float(ann["duration"]),
                    "description": str(ann["description"]),
                }
                for ann in raw.annotations
            ]
        else:
            raise ValueError(f"Unsupported recording format: {self.ext}")

    def read_slice(
        self, start_sample: int, stop_sample: int
    ) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
        """Reads [start_sample, stop_sample) across EEG channels (uV) and ECG (mV)."""
        start = max(0, int(start_sample))
        stop = min(self.total_samples, int(stop_sample))
        if stop <= start:
            return {ch: np.array([], dtype=float) for ch in self.eeg_channels}, None

        if self.ext == ".csv":
            eeg_slice = {ch: self._csv_eeg[ch][start:stop] for ch in self.eeg_channels}
            ecg_slice = self._csv_ecg[start:stop] if self._csv_ecg is not None else None
            return eeg_slice, ecg_slice

        # Lazy EDF slice reading via MNE
        eeg_slice = {}
        for ch_label, idx in self._eeg_pick_map.items():
            data = self._raw.get_data(picks=[idx], start=start, stop=stop, units="uV")[0]
            eeg_slice[ch_label] = np.asarray(data, dtype=float)

        ecg_slice = None
        if self._ecg_pick_idx is not None:
            ecg_data = self._raw.get_data(
                picks=[self._ecg_pick_idx], start=start, stop=stop, units="mV"
            )[0]
            ecg_slice = np.asarray(ecg_data, dtype=float)

        return eeg_slice, ecg_slice

    def close(self) -> None:
        if self._raw is not None:
            try:
                self._raw.close()
            except Exception:
                pass
            self._raw = None
