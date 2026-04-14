"""
ModelTrainer: Handles model training, hyperparameter config, and persistence.
"""

import logging
import os
import pickle
import time
from typing import Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator
from .config import get_model_path

logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Encapsulates model selection, training, and serialisation.
    OOP design allows easy model swapping — change _build_model() only.
    """

    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model: Optional[BaseEstimator] = None
        self.training_time: float = 0.0

    def _build_model(self) -> BaseEstimator:
        """Factory method — swap this to change the underlying algorithm."""
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,  # uses all CPU cores — demonstrates multithreading awareness
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "ModelTrainer":
        """Train the model and record elapsed time."""
        logger.info(
            f"Training RandomForest — n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}"
        )
        self.model = self._build_model()
        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = round(time.time() - start, 4)
        logger.info(f"Training complete in {self.training_time}s.")
        return self

    def save(self, path: Optional[str] = None) -> str:
        """Serialise trained model to disk."""
        if self.model is None:
            raise RuntimeError("Call train() before save().")
        if path is None:
            path = get_model_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {path}.")
        return path

    @classmethod
    def load(cls, path: Optional[str] = None) -> BaseEstimator:
        """Load a previously saved model from disk."""
        if path is None:
            path = get_model_path()
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {path}.")
        return model

    def get_metadata(self) -> dict:
        """Return training metadata for reporting."""
        return {
            "algorithm": "RandomForestClassifier",
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "training_time_seconds": self.training_time,
        }
