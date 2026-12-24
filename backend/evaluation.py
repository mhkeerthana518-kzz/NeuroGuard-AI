
"""
NeuroGuard AI - Model Evaluation Module
=======================================
Calculates classification metrics, false alarm rate,
ROC curve points, and prediction lead time.
"""

import numpy as np
from typing import Dict, Any, Optional, List

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

import config


def calculate_sample_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Calculates sample-level classification metrics."""

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError("True labels and predictions must have equal lengths.")

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0 else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if (tp + tn + fp + fn) > 0 else 0.0
    )

    # ROC-AUC is undefined when only one true class is present.
    roc_auc = None

    if y_probs is not None:
        y_probs = np.asarray(y_probs).ravel()

        if len(y_probs) != len(y_true):
            raise ValueError("Probability count must match true labels.")

        if (
            len(np.unique(y_true)) == 2
            and np.all(np.isfinite(y_probs))
        ):
            try:
                roc_auc = float(roc_auc_score(y_true, y_probs))
            except ValueError:
                roc_auc = None

    return {
        "confusion_matrix": cm,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision), 4),
        "f1_score": round(float(f1), 4),
        "accuracy": round(float(accuracy), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None
    }


def calculate_false_alarm_rate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window_step_sec: float = config.WINDOW_STEP_SEC,
    refractory_sec: float = 300.0
) -> Dict[str, float]:
    """
    Calculates false alarm episodes per interictal hour.

    Consecutive or nearby false-positive windows within the
    refractory interval are grouped into one alarm episode.
    """

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError("True labels and predictions must have equal lengths.")

    if window_step_sec <= 0 or refractory_sec < 0:
        raise ValueError("Window step must be positive and refractory time non-negative.")

    interictal_mask = (y_true == 0)
    total_interictal_windows = int(np.sum(interictal_mask))

    if total_interictal_windows == 0:
        return {
            "far_per_hour": 0.0,
            "interictal_duration_hours": 0.0,
            "false_alarms_count": 0
        }

    interictal_hours = (
        total_interictal_windows * window_step_sec / 3600.0
    )

    refractory_windows = int(np.ceil(
        refractory_sec / window_step_sec
    ))

    false_episodes = 0
    last_alarm_index = None

    # Use original indices so gaps between interictal periods
    # are not accidentally treated as consecutive windows.
    for i in range(len(y_true)):

        if y_true[i] != 0 or y_pred[i] != 1:
            continue

        if (
            last_alarm_index is None
            or i - last_alarm_index > refractory_windows
        ):
            false_episodes += 1
            last_alarm_index = i

    far = (
        false_episodes / interictal_hours
        if interictal_hours > 0 else 0.0
    )

    return {
        "far_per_hour": round(float(far), 3),
        "interictal_duration_hours": round(float(interictal_hours), 3),
        "false_alarms_count": int(false_episodes)
    }


def calculate_prediction_lead_time(
    window_timestamps_sec: np.ndarray,
    y_pred: np.ndarray,
    seizure_onset_sec: Optional[float],
    sph_sec: float = config.SPH_MIN * 60.0,
    preictal_window_sec: float = config.PREICTAL_DURATION_MIN * 60.0
) -> Optional[float]:
    """
    Calculates time between the first valid alarm and seizure onset.

    Returns None if no valid alarm or seizure annotation exists.
    """

    if seizure_onset_sec is None:
        return None

    timestamps = np.asarray(window_timestamps_sec).ravel()
    predictions = np.asarray(y_pred).ravel()

    if len(timestamps) != len(predictions) or len(timestamps) == 0:
        return None

    if sph_sec < 0 or preictal_window_sec < 0:
        return None

    if not np.all(np.isfinite(timestamps)):
        return None

    if not np.all(np.diff(timestamps) >= 0):
        return None

    preictal_start = (
        seizure_onset_sec - preictal_window_sec - sph_sec
    )

    valid_mask = (
        (predictions == 1)
        & (timestamps >= preictal_start)
        & (timestamps < seizure_onset_sec)
    )

    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) == 0:
        return None

    first_alarm_sec = float(timestamps[valid_indices[0]])

    lead_time_min = (
        seizure_onset_sec - first_alarm_sec
    ) / 60.0

    return round(float(lead_time_min), 2)


def calculate_roc_curve_points(
    y_true: np.ndarray,
    y_probs: Optional[np.ndarray]
) -> Dict[str, List[float]]:
    """Calculates ROC curve points when both classes are available."""

    if y_probs is None:
        return {"fpr": [], "tpr": []}

    y_true = np.asarray(y_true).ravel()
    y_probs = np.asarray(y_probs).ravel()

    if (
        len(y_true) != len(y_probs)
        or len(np.unique(y_true)) < 2
        or not np.all(np.isfinite(y_probs))
    ):
        return {"fpr": [], "tpr": []}

    try:
        fpr, tpr, _ = roc_curve(y_true, y_probs)

        return {
            "fpr": [float(round(x, 4)) for x in fpr],
            "tpr": [float(round(x, 4)) for x in tpr]
        }

    except ValueError:
        return {"fpr": [], "tpr": []}


def compare_models(
    metrics_eeg: Dict[str, Any],
    metrics_multi: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compares EEG-only and EEG + ECG model metrics.
    Does not claim statistical significance.
    """

    sens_diff = (
        metrics_multi.get("sensitivity", 0.0)
        - metrics_eeg.get("sensitivity", 0.0)
    )

    spec_diff = (
        metrics_multi.get("specificity", 0.0)
        - metrics_eeg.get("specificity", 0.0)
    )

    prec_diff = (
        metrics_multi.get("precision", 0.0)
        - metrics_eeg.get("precision", 0.0)
    )

    f1_diff = (
        metrics_multi.get("f1_score", 0.0)
        - metrics_eeg.get("f1_score", 0.0)
    )

    far_diff = (
        metrics_multi.get("far_per_hour", 0.0)
        - metrics_eeg.get("far_per_hour", 0.0)
    )

    if sens_diff > 0.02 and far_diff <= 0:
        conclusion = (
            "The EEG + ECG model showed higher sensitivity "
            "while maintaining or reducing the false alarm rate."
        )
        is_superior = True

    elif sens_diff >= -0.01 and far_diff < -0.05:
        conclusion = (
            "The EEG + ECG model showed a lower false alarm rate "
            "with comparable sensitivity."
        )
        is_superior = True

    elif abs(sens_diff) <= 0.02 and abs(far_diff) <= 0.05:
        conclusion = (
            "Both models showed comparable performance "
            "on this evaluation split."
        )
        is_superior = False

    else:
        conclusion = (
            "The EEG + ECG model did not show a clear overall "
            "advantage on this evaluation split."
        )
        is_superior = False

    return {
        "sensitivity_diff": round(float(sens_diff), 4),
        "specificity_diff": round(float(spec_diff), 4),
        "precision_diff": round(float(prec_diff), 4),
        "f1_diff": round(float(f1_diff), 4),
        "far_diff": round(float(far_diff), 4),
        "is_multimodal_superior": is_superior,
        "conclusion": conclusion
    }
