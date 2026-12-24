"""
NeuroGuard AI - FastAPI Application Entrypoint
Exposes REST API and WebSocket endpoints integrating with the existing Python backend/.
"""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

# Ensure NeuroGuard_AI root is on sys.path regardless of launch directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from backend.trainer import build_demonstration_dataset, train_and_evaluate_models
from backend.eeg_model import EEGOnlyModel
from backend.multimodal_model import MultimodalModel
from utils.helpers import load_metrics

from api.schemas import FalseAlarmConfig, MonitoringStartRequest, RetrainRequest
from api.recording_service import (
    UPLOADS_DIR,
    list_all_recordings,
    _inspect_csv_fast,
    _inspect_edf_fast,
)
from api.streaming import MonitoringSessionManager


app = FastAPI(
    title="NeuroGuard AI API",
    description=(
        "FastAPI backend for Early Prediction of Epileptic Seizures Using "
        "Multimodal EEG and ECG Signals with False Alarm Reduction."
    ),
    version=config.VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

session_manager = MonitoringSessionManager()
_cached_pr_and_importance: Optional[Dict[str, Any]] = None
PR_CACHE_PATH = config.MODELS_DIR / "pr_cache.json"


def _compute_pr_and_feature_importance(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Computes genuine Precision-Recall curve points and feature importances
    from the saved .joblib models and the patient-wise evaluation test split.
    Cached in memory and on disk (models/pr_cache.json) after first computation.
    """
    global _cached_pr_and_importance
    if not force_refresh and _cached_pr_and_importance is not None:
        return _cached_pr_and_importance

    if not force_refresh and PR_CACHE_PATH.is_file():
        try:
            with open(PR_CACHE_PATH, "r", encoding="utf-8") as f:
                _cached_pr_and_importance = json.load(f)
                return _cached_pr_and_importance
        except Exception:
            pass

    result: Dict[str, Any] = {
        "eeg_pr_curve": {"precision": [], "recall": [], "average_precision": None},
        "multimodal_pr_curve": {"precision": [], "recall": [], "average_precision": None},
        "eeg_feature_importance": [],
        "multimodal_feature_importance": [],
    }

    try:
        eeg_model = session_manager.eeg_model
        multi_model = session_manager.multimodal_model

        if eeg_model and eeg_model.is_trained:
            imp = eeg_model.get_feature_importances()
            if imp is not None and len(eeg_model.feature_names) == len(imp):
                pairs = sorted(
                    zip(eeg_model.feature_names, imp.tolist()),
                    key=lambda x: x[1],
                    reverse=True,
                )[:12]
                result["eeg_feature_importance"] = [
                    {"feature": k, "importance": round(float(v), 5)} for k, v in pairs
                ]

        if multi_model and multi_model.is_trained:
            imp = multi_model.get_feature_importances()
            if imp is not None and len(multi_model.feature_names) == len(imp):
                pairs = sorted(
                    zip(multi_model.feature_names, imp.tolist()),
                    key=lambda x: x[1],
                    reverse=True,
                )[:12]
                result["multimodal_feature_importance"] = [
                    {"feature": k, "importance": round(float(v), 5)} for k, v in pairs
                ]

        if eeg_model and multi_model and eeg_model.is_trained and multi_model.is_trained:
            X_eeg, X_multi, y, pids, _, _, _ = build_demonstration_dataset()
            unique_patients = np.unique(pids)
            if len(unique_patients) >= 2:
                test_count = max(1, int(round(len(unique_patients) * config.TEST_SPLIT_RATIO)))
                test_patients = unique_patients[-test_count:]
                test_idx = np.isin(pids, test_patients)

                y_test = y[test_idx]
                if len(np.unique(y_test)) == 2:
                    prob_eeg = eeg_model.predict_proba(X_eeg[test_idx])
                    p_e, r_e, _ = precision_recall_curve(y_test, prob_eeg)
                    ap_e = average_precision_score(y_test, prob_eeg)
                    result["eeg_pr_curve"] = {
                        "precision": [round(float(x), 4) for x in p_e],
                        "recall": [round(float(x), 4) for x in r_e],
                        "average_precision": round(float(ap_e), 4),
                    }

                    prob_multi = multi_model.predict_proba(X_multi[test_idx])
                    p_m, r_m, _ = precision_recall_curve(y_test, prob_multi)
                    ap_m = average_precision_score(y_test, prob_multi)
                    result["multimodal_pr_curve"] = {
                        "precision": [round(float(x), 4) for x in p_m],
                        "recall": [round(float(x), 4) for x in r_m],
                        "average_precision": round(float(ap_m), 4),
                    }
    except Exception:
        pass

    _cached_pr_and_importance = result
    try:
        with open(PR_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    except Exception:
        pass
    return result


@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    return session_manager.get_status()


@app.get("/api/recordings")
def get_recordings() -> Dict[str, Any]:
    recordings = list_all_recordings()
    return {
        "count": len(recordings),
        "recordings": [r.model_dump() for r in recordings],
    }


@app.post("/api/upload")
async def upload_recording(
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in (".edf", ".csv"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Upload .edf or .csv recordings.",
        )

    dest = UPLOADS_DIR / safe_name
    try:
        with open(dest, "wb") as out_file:
            shutil.copyfileobj(file.file, out_file)
    finally:
        await file.close()

    if dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    meta = (
        _inspect_edf_fast(dest, "uploaded")
        if ext == ".edf"
        else _inspect_csv_fast(dest, "uploaded")
    )

    if meta.validation_status == "invalid":
        raise HTTPException(status_code=422, detail=meta.validation_message)

    return {
        "message": "Recording uploaded and validated.",
        "recording": meta.model_dump(),
    }


@app.post("/api/monitoring/start")
async def start_monitoring(req: MonitoringStartRequest) -> Dict[str, Any]:
    try:
        return await session_manager.start_monitoring(
            recording_id=req.recording_id,
            model_mode=req.model_mode,
            playback_speed=req.playback_speed,
            start_offset_sec=req.start_offset_sec,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/monitoring/stop")
async def stop_monitoring() -> Dict[str, Any]:
    return await session_manager.stop_monitoring()


@app.post("/api/monitoring/pause")
def pause_monitoring() -> Dict[str, Any]:
    return session_manager.pause_monitoring()


@app.post("/api/monitoring/resume")
def resume_monitoring() -> Dict[str, Any]:
    return session_manager.resume_monitoring()


@app.get("/api/signals/latest")
def get_latest_signals() -> Dict[str, Any]:
    return session_manager.latest_signals


@app.get("/api/prediction/latest")
def get_latest_prediction() -> Dict[str, Any]:
    return session_manager.latest_prediction


@app.get("/api/alarms")
def get_alarms() -> Dict[str, Any]:
    return {
        "total": len(session_manager.alarms_history),
        "confirmed_count": session_manager.confirmed_alerts_count,
        "suppressed_count": session_manager.suppressed_alerts_count,
        "alarms": list(reversed(session_manager.alarms_history[-100:])),
    }


@app.get("/api/model/performance")
def get_model_performance() -> Dict[str, Any]:
    metrics = load_metrics()
    if metrics is None:
        return {
            "trained": False,
            "message": "No evaluation metrics found. Train models first.",
            "sph_min": config.SPH_MIN,
            "preictal_duration_min": config.PREICTAL_DURATION_MIN,
        }

    extra = _compute_pr_and_feature_importance()
    return {
        "trained": True,
        "sph_min": config.SPH_MIN,
        "preictal_duration_min": config.PREICTAL_DURATION_MIN,
        "window_length_sec": config.WINDOW_LENGTH_SEC,
        "window_step_sec": config.WINDOW_STEP_SEC,
        "metrics": metrics,
        **extra,
    }


@app.post("/api/model/retrain")
def retrain_models(req: RetrainRequest) -> Dict[str, Any]:
    global _cached_pr_and_importance
    _cached_pr_and_importance = None
    if PR_CACHE_PATH.is_file():
        PR_CACHE_PATH.unlink(missing_ok=True)
    metrics = train_and_evaluate_models(
        algorithm=req.algorithm,
        test_ratio=req.test_ratio,
        force_retrain=req.force_retrain,
    )
    session_manager.load_models()
    extra = _compute_pr_and_feature_importance(force_refresh=True)
    return {
        "trained": True,
        "sph_min": config.SPH_MIN,
        "preictal_duration_min": config.PREICTAL_DURATION_MIN,
        "metrics": metrics,
        **extra,
    }


@app.get("/api/false-alarm/statistics")
def get_false_alarm_statistics() -> Dict[str, Any]:
    return session_manager.get_false_alarm_statistics()


@app.put("/api/false-alarm/config")
@app.post("/api/false-alarm/config")
def update_false_alarm_config(cfg: FalseAlarmConfig) -> Dict[str, Any]:
    updated = session_manager.update_fa_config(cfg)
    return {
        "message": "False-alarm reduction configuration updated.",
        "config": updated.model_dump(),
        "statistics": session_manager.get_false_alarm_statistics(),
    }


@app.websocket("/ws/monitoring")
async def websocket_monitoring(websocket: WebSocket) -> None:
    await websocket.accept()
    queue = session_manager.subscribe()
    try:
        # Send immediate snapshot on connect
        await websocket.send_json({
            "type": "telemetry",
            "status": session_manager.get_status(),
            "signals": session_manager.latest_signals,
            "prediction": session_manager.latest_prediction,
            "false_alarm": session_manager.get_false_alarm_statistics(),
            "alarms": list(reversed(session_manager.alarms_history[-30:])),
        })

        async def _reader():
            while True:
                msg = await websocket.receive_json()
                action = msg.get("action")
                if action == "pause":
                    session_manager.pause_monitoring()
                elif action == "resume":
                    session_manager.resume_monitoring()
                elif action == "stop":
                    await session_manager.stop_monitoring()

        reader_task = asyncio.create_task(_reader())
        try:
            while True:
                payload = await queue.get()
                await websocket.send_json(payload)
        finally:
            reader_task.cancel()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        session_manager.unsubscribe(queue)
