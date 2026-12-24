
"""
NeuroGuard AI - Training and Benchmarking Pipeline
==================================================
Trains and evaluates:
1. EEG-only baseline model
2. EEG + ECG multimodal model

Uses synthetic demonstration data and patient-wise splitting.
Results are intended for academic demonstration only.
"""

import numpy as np
from typing import Dict, Any, Tuple, List

from sklearn.model_selection import train_test_split

import config

from utils.helpers import (
    generate_synthetic_eeg_ecg,
    save_metrics,
    load_metrics
)

from backend.preprocessing import Preprocessor
from backend.synchronization import SignalSynchronizer
from backend.segmentation import SignalSegmenter
from backend.feature_extraction import extract_features_from_segments
from backend.eeg_model import EEGOnlyModel
from backend.multimodal_model import MultimodalModel

from backend.evaluation import (
    calculate_sample_metrics,
    calculate_false_alarm_rate,
    calculate_roc_curve_points,
    compare_models
)


def build_demonstration_dataset(
    n_patients: int = 4,
    records_per_patient: int = 3,
    record_duration_sec: float = 120.0,
    fs: float = 256.0
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, List[str], List[str]
]:
    """
    Creates a synthetic multi-patient EEG and ECG dataset.

    Returns:
        EEG features, multimodal features, labels,
        patient IDs, timestamps, EEG feature names,
        and multimodal feature names.
    """

    if n_patients < 2:
        raise ValueError("At least two patients are required.")

    if records_per_patient < 1:
        raise ValueError("At least one recording per patient is required.")

    if record_duration_sec <= 0 or fs <= 0:
        raise ValueError("Recording duration and sampling rate must be positive.")

    preprocessor = Preprocessor()
    synchronizer = SignalSynchronizer()
    segmenter = SignalSegmenter()

    all_X_eeg = []
    all_X_multi = []
    all_y = []
    all_pids = []
    all_timestamps = []

    eeg_names = []
    multi_names = []

    for p_idx in range(n_patients):

        pid = f"SUBJ-SIM-{p_idx + 1:02d}"

        for r_idx in range(records_per_patient):

            state = "preictal" if r_idx % 3 == 0 else "interictal"
            seed = (p_idx * 100) + (r_idx * 10) + 7

            # 1. Generate synthetic EEG and ECG
            df, meta = generate_synthetic_eeg_ecg(
                duration_sec=record_duration_sec,
                fs=fs,
                state=state,
                random_seed=seed,
                add_realistic_artifacts=True
            )

            eeg_dict = {
                col: df[col].values
                for col in meta["eeg_channels"]
            }

            ecg_sig = df["ECG"].values

            # 2. Preprocess signals
            filt_eeg, filt_ecg = preprocessor.process_recording(
                eeg_dict,
                ecg_sig,
                fs_eeg=fs,
                fs_ecg=fs,
                normalize=False
            )

            # 3. Synchronize signals
            t_sync, s_eeg, s_ecg, c_fs = (
                synchronizer.synchronize_streams(
                    filt_eeg,
                    filt_ecg,
                    fs_eeg=fs,
                    fs_ecg=fs
                )
            )

            # 4. Segment recording
            segments = segmenter.segment_recording(
                t_sync,
                s_eeg,
                s_ecg,
                c_fs,
                seizure_intervals=[],
                exclude_non_training=True,
                explicit_state=state
            )

            if len(segments) == 0:
                continue

            # 5. Extract features
            (
                X_eeg_b,
                X_m_b,
                y_b,
                e_nm,
                m_nm,
                ts_b
            ) = extract_features_from_segments(segments, c_fs)

            if len(y_b) == 0:
                continue

            if not eeg_names:
                eeg_names = e_nm
                multi_names = m_nm

            all_X_eeg.append(X_eeg_b)
            all_X_multi.append(X_m_b)
            all_y.append(y_b)

            all_pids.extend([pid] * len(y_b))
            all_timestamps.append(ts_b)

    # 6. Validate generated dataset
    if not all_X_eeg or not all_X_multi or not all_y:
        raise ValueError(
            "Synthetic dataset generation produced no valid training samples."
        )

    X_eeg = np.vstack(all_X_eeg)
    X_multi = np.vstack(all_X_multi)
    y = np.concatenate(all_y)

    pids = np.asarray(all_pids)
    timestamps = np.concatenate(all_timestamps)

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Generated dataset must contain both interictal and preictal classes."
        )

    if len(X_eeg) != len(y) or len(X_multi) != len(y):
        raise ValueError("Feature and label counts do not match.")

    return (
        X_eeg,
        X_multi,
        y,
        pids,
        timestamps,
        eeg_names,
        multi_names
    )


def train_and_evaluate_models(
    algorithm: str = config.MODEL_ALGORITHM,
    test_ratio: float = config.TEST_SPLIT_RATIO,
    force_retrain: bool = False
) -> Dict[str, Any]:
    """
    Trains both models and evaluates them on the same
    held-out patient-wise synthetic test split.
    """

    if not 0 < test_ratio < 1:
        raise ValueError("Test ratio must be between 0 and 1.")

    # 1. Load existing trained results if available
    existing_metrics = load_metrics()

    if existing_metrics is not None and not force_retrain:
        if (
            config.EEG_MODEL_PATH.exists()
            and config.MULTIMODAL_MODEL_PATH.exists()
            and "roc_curve" in existing_metrics.get("eeg_only", {})
        ):
            return existing_metrics

    # 2. Build synthetic dataset
    (
        X_eeg,
        X_multi,
        y,
        pids,
        timestamps,
        eeg_names,
        multi_names
    ) = build_demonstration_dataset()

    # 3. Patient-wise train-test split
    unique_patients = np.unique(pids)

    if len(unique_patients) >= 2:

        test_patient_count = max(
            1,
            int(round(len(unique_patients) * test_ratio))
        )

        if test_patient_count >= len(unique_patients):
            raise ValueError(
                "Not enough patients for a separate training and test set."
            )

        test_patients = unique_patients[-test_patient_count:]
        train_patients = unique_patients[:-test_patient_count]

        train_idx = np.isin(pids, train_patients)
        test_idx = np.isin(pids, test_patients)

    else:
        indices = np.arange(len(y))

        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            stratify=y,
            random_state=config.RANDOM_SEED
        )

    if not np.any(train_idx) or not np.any(test_idx):
        raise ValueError("Training or test split is empty.")

    X_train_eeg = X_eeg[train_idx]
    X_test_eeg = X_eeg[test_idx]

    X_train_multi = X_multi[train_idx]
    X_test_multi = X_multi[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_patients = np.unique(pids[train_idx])
    test_patients = np.unique(pids[test_idx])

    if np.intersect1d(train_patients, test_patients).size > 0:
        raise ValueError("Patient overlap detected between training and test sets.")

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training data must contain both classes.")

    # 4. Train EEG-only model
    eeg_model = EEGOnlyModel(
        algorithm=algorithm,
        random_seed=config.RANDOM_SEED
    )

    eeg_model.fit(
        X_train_eeg,
        y_train,
        feature_names=eeg_names
    )

    eeg_model.save()

    # 5. Train EEG + ECG model
    multi_model = MultimodalModel(
        algorithm=algorithm,
        random_seed=config.RANDOM_SEED
    )

    multi_model.fit(
        X_train_multi,
        y_train,
        feature_names=multi_names
    )

    multi_model.save()

    # 6. Evaluate EEG-only model
    pred_eeg = eeg_model.predict(X_test_eeg)
    prob_eeg = eeg_model.predict_proba(X_test_eeg)

    metrics_eeg = calculate_sample_metrics(
        y_test,
        pred_eeg,
        prob_eeg
    )

    metrics_eeg.update(
        calculate_false_alarm_rate(y_test, pred_eeg)
    )

    metrics_eeg["roc_curve"] = calculate_roc_curve_points(
        y_test,
        prob_eeg
    )

    # 7. Evaluate multimodal model
    pred_multi = multi_model.predict(X_test_multi)
    prob_multi = multi_model.predict_proba(X_test_multi)

    metrics_multi = calculate_sample_metrics(
        y_test,
        pred_multi,
        prob_multi
    )

    metrics_multi.update(
        calculate_false_alarm_rate(y_test, pred_multi)
    )

    metrics_multi["roc_curve"] = calculate_roc_curve_points(
        y_test,
        prob_multi
    )

    # 8. Lead time is not calculated here.
    # The synthetic recordings do not contain an observed seizure onset.
    metrics_eeg["lead_time_min"] = None
    metrics_multi["lead_time_min"] = None

    # 9. Compare both models
    comparison = compare_models(
        metrics_eeg,
        metrics_multi
    )

    # 10. Prepare results
    results = {
        "algorithm": algorithm,
        "is_simulated": True,
        "evaluation_source": (
            "Synthetic Multi-Patient Demonstration Cohort"
        ),
        "test_sample_count": int(len(y_test)),
        "interictal_test_count": int(np.sum(y_test == 0)),
        "preictal_test_count": int(np.sum(y_test == 1)),
        "training_patient_count": int(len(train_patients)),
        "testing_patient_count": int(len(test_patients)),
        "eeg_only": metrics_eeg,
        "multimodal": metrics_multi,
        "comparison": comparison,
        "feature_count_eeg": int(len(eeg_names)),
        "feature_count_multimodal": int(len(multi_names)),
        "top_eeg_features": eeg_names[:8],
        "top_multi_features": multi_names[:8]
    }

    # 11. Save evaluation results
    save_metrics(results)

    return results
