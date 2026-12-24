"""
NeuroGuard AI - Multimodal EEG + ECG Model
"""

import joblib
import numpy as np
from pathlib import Path
from typing import Optional, List

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config


class MultimodalModel:
    """Classifier combining EEG and ECG features."""

    def __init__(
        self,
        algorithm: str = config.MODEL_ALGORITHM,
        random_seed: int = config.RANDOM_SEED
    ):
        self.algorithm = algorithm
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []
        self.is_trained = False

        if self.algorithm == "LogisticRegression":
            self.model = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=self.random_seed
            )
        else:
            self.model = RandomForestClassifier(**config.RF_PARAMS)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[List[str]] = None
    ):
        """Train the multimodal model."""

        if feature_names:
            self.feature_names = feature_names

        X_clean = np.nan_to_num(
            X_train,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        self.scaler.fit(X_clean)
        X_scaled = self.scaler.transform(X_clean)

        self.model.fit(X_scaled, y_train)
        self.is_trained = True

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels: 0 = Interictal, 1 = Preictal."""

        if not self.is_trained:
            raise RuntimeError("Multimodal model is not trained.")

        X_clean = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        X_scaled = self.scaler.transform(X_clean)

        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of the Preictal class (1)."""

        if not self.is_trained:
            raise RuntimeError("Multimodal model is not trained.")

        X_clean = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        X_scaled = self.scaler.transform(X_clean)
        probabilities = self.model.predict_proba(X_scaled)

        classes = list(self.model.classes_)

        if 1 not in classes:
            raise ValueError(
                "Preictal class (1) was not found during training."
            )

        preictal_index = classes.index(1)

        return probabilities[:, preictal_index]

    def get_feature_importances(self) -> Optional[np.ndarray]:
        """Return feature importance scores."""

        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_

        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_[0])

        return None

    def save(
        self,
        model_path: Path = config.MULTIMODAL_MODEL_PATH,
        scaler_path: Path = config.MULTIMODAL_SCALER_PATH
    ) -> None:
        """Save the trained model and scaler."""

        model_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model,
            "feature_names": self.feature_names,
            "algorithm": self.algorithm,
            "is_trained": self.is_trained
        }

        joblib.dump(payload, model_path)
        joblib.dump(self.scaler, scaler_path)

    @classmethod
    def load(
        cls,
        model_path: Path = config.MULTIMODAL_MODEL_PATH,
        scaler_path: Path = config.MULTIMODAL_SCALER_PATH
    ):
        """Load a previously trained model and scaler."""

        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found: {model_path} or {scaler_path}"
            )

        payload = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        instance = cls(
            algorithm=payload.get(
                "algorithm",
                config.MODEL_ALGORITHM
            )
        )

        instance.model = payload["model"]
        instance.scaler = scaler
        instance.feature_names = payload.get("feature_names", [])
        instance.is_trained = payload.get("is_trained", True)

        return instance