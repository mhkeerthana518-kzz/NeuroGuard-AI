
"""
NeuroGuard AI - Configuration Module
Central settings for signals, preprocessing, segmentation and ML.
"""

from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

for folder in (
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    SAMPLE_DATA_DIR, MODELS_DIR, ASSETS_DIR
):
    folder.mkdir(parents=True, exist_ok=True)


def validate_file_path(file_path):
    """Check whether a file exists and is a valid file."""
    path = Path(file_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    return path


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

PROJECT_NAME = "NeuroGuard AI"
PROJECT_SUBTITLE = "Early Epileptic Seizure Prediction Using EEG and ECG"
PROJECT_FULL_TITLE = (
    "NeuroGuard AI – Early Epileptic Seizure Prediction Using EEG and ECG"
)

VERSION = "1.1.0"

ACADEMIC_DISCLAIMER = (
    "NeuroGuard AI is an educational and academic research prototype. "
    "It is not clinically validated or a certified medical device. "
    "It must not be used for medical diagnosis, patient monitoring, "
    "or guaranteed seizure warnings."
)


# --------------------------------------------------
# SIGNAL SAMPLING RATES
# --------------------------------------------------

DEFAULT_EEG_SAMPLING_RATE = 256.0
DEFAULT_ECG_SAMPLING_RATE = 256.0
COMMON_TARGET_SAMPLING_RATE = 256.0


# --------------------------------------------------
# FILTER PARAMETERS
# --------------------------------------------------

EEG_BANDPASS_LOW = 0.5
EEG_BANDPASS_HIGH = 45.0
EEG_FILTER_ORDER = 4

ECG_BANDPASS_LOW = 0.5
ECG_BANDPASS_HIGH = 40.0
ECG_FILTER_ORDER = 3

NOTCH_FREQ = 50.0
NOTCH_QUALITY_FACTOR = 30.0


# --------------------------------------------------
# SEGMENTATION PARAMETERS
# --------------------------------------------------

WINDOW_LENGTH_SEC = 5.0
WINDOW_OVERLAP_RATIO = 0.5
WINDOW_STEP_SEC = WINDOW_LENGTH_SEC * (1.0 - WINDOW_OVERLAP_RATIO)


# --------------------------------------------------
# PREDICTION TIMING
# --------------------------------------------------

PREICTAL_DURATION_MIN = 15.0
SPH_MIN = 5.0
POSTICTAL_EXCLUSION_MIN = 30.0
INTERICTAL_BUFFER_HOURS = 2.0


# --------------------------------------------------
# EEG AND ECG CHANNEL NAMES
# --------------------------------------------------

STANDARD_EEG_CHANNELS = [
    "FP1", "FP2", "F3", "F4", "C3", "C4",
    "P3", "P4", "O1", "O2", "F7", "F8",
    "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ",
    "EEG FP1-REF", "EEG FP2-REF",
    "EEG C3-REF", "EEG C4-REF"
]

STANDARD_ECG_CHANNELS = [
    "ECG", "EKG", "ECG1", "ECG2",
    "ECG-REF", "POL ECG", "HEART", "LEAD II"
]


# --------------------------------------------------
# FREQUENCY BANDS
# --------------------------------------------------

FREQ_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


# --------------------------------------------------
# MACHINE LEARNING
# --------------------------------------------------

RANDOM_SEED = 42
TEST_SPLIT_RATIO = 0.25
MODEL_ALGORITHM = "RandomForest"

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 12,
    "min_samples_split": 4,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1
}


# --------------------------------------------------
# MODEL FILE PATHS
# --------------------------------------------------

EEG_MODEL_PATH = MODELS_DIR / "eeg_only_model.joblib"
MULTIMODAL_MODEL_PATH = MODELS_DIR / "multimodal_model.joblib"

EEG_SCALER_PATH = MODELS_DIR / "eeg_scaler.joblib"
MULTIMODAL_SCALER_PATH = MODELS_DIR / "multimodal_scaler.joblib"

METRICS_HISTORY_PATH = MODELS_DIR / "evaluation_metrics.json"


# --------------------------------------------------
# PREDICTION THRESHOLD
# --------------------------------------------------

DECISION_THRESHOLD = 0.50
ALARM_PERSISTENCE_WINDOWS = 3
