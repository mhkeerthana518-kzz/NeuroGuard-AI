"""
Pydantic request/response schemas for the NeuroGuard AI FastAPI service.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class FalseAlarmConfig(BaseModel):
    probability_threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    consecutive_windows: int = Field(default=3, ge=1, le=20)
    cooldown_sec: float = Field(default=300.0, ge=0.0, le=3600.0)
    signal_quality_check: bool = Field(default=True)
    min_quality_score: float = Field(default=0.45, ge=0.0, le=1.0)


class MonitoringStartRequest(BaseModel):
    recording_id: str
    model_mode: str = Field(default="multimodal", pattern="^(multimodal|eeg_only|ecg_only)$")
    playback_speed: float = Field(default=1.0, ge=0.25, le=10.0)
    start_offset_sec: float = Field(default=0.0, ge=0.0)


class RetrainRequest(BaseModel):
    algorithm: str = Field(default="RandomForest", pattern="^(RandomForest|LogisticRegression)$")
    test_ratio: float = Field(default=0.25, gt=0.05, lt=0.5)
    force_retrain: bool = Field(default=True)


class RecordingMetadata(BaseModel):
    id: str
    filename: str
    source_type: str  # "sample_simulated" | "clinical_edf" | "uploaded"
    is_simulated: bool
    format: str
    patient_id: str
    recording_id_hash: str
    sampling_frequency: float
    ecg_sampling_frequency: Optional[float]
    duration_sec: float
    channel_count: int
    eeg_channels: List[str]
    all_channels: List[str]
    has_ecg: bool
    paired_modalities: bool
    validation_status: str  # "valid" | "warning" | "invalid"
    validation_message: str
    annotations: List[Dict[str, Any]] = Field(default_factory=list)
    file_size_mb: float
