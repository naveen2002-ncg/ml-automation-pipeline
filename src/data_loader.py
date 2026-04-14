"""
DataLoader: Handles dataset loading, validation, and train/test splitting.
"""

import logging
from typing import Tuple
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Responsible for loading and preparing data for the ML pipeline.
    Supports extensibility — swap load() to use any dataset or file source.
    """

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.data = None
        self.target = None
        self.feature_names = None
        self.target_names = None

    def load(self) -> "DataLoader":
        """Load the Iris dataset (swap this method for any real data source)."""
        logger.info("Loading dataset...")
        dataset = load_iris()
        self.data = dataset.data
        self.target = dataset.target
        self.feature_names = list(dataset.feature_names)
        self.target_names = list(dataset.target_names)
        logger.info(
            f"Dataset loaded: {self.data.shape[0]} samples, "
            f"{self.data.shape[1]} features, "
            f"{len(self.target_names)} classes."
        )
        return self

    def split(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets."""
        if self.data is None:
            raise RuntimeError("Call load() before split().")
        X_train, X_test, y_train, y_test = train_test_split(
            self.data,
            self.target,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.target,
        )
        logger.info(
            f"Split complete — train: {len(X_train)}, test: {len(X_test)}"
        )
        return X_train, X_test, y_train, y_test

    def get_metadata(self) -> dict:
        """Return dataset metadata for reporting."""
        return {
            "num_samples": int(self.data.shape[0]) if self.data is not None else 0,
            "num_features": int(self.data.shape[1]) if self.data is not None else 0,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "test_size": self.test_size,
        }
