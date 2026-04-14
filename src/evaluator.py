"""
Evaluator: Computes classification metrics and threshold checks for CI/CD gates.
"""

import logging
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.base import BaseEstimator
from .config import get_accuracy_threshold

logger = logging.getLogger(__name__)

class Evaluator:
    """
    Runs model evaluation and enforces quality thresholds.
    Threshold checks act as automated gates in the CI/CD pipeline.
    """

    def __init__(self, threshold: float | None = None):
        self.threshold = get_accuracy_threshold() if threshold is None else threshold
        self._metrics: dict = {}

    def score(self, model: BaseEstimator, X_test: np.ndarray, y_test: np.ndarray) -> "Evaluator":
        """Run all evaluation metrics against the test set."""
        logger.info("Running evaluation...")
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred).tolist()

        self._metrics = {
            "accuracy": round(accuracy, 4),
            "precision_macro": round(report["macro avg"]["precision"], 4),
            "recall_macro": round(report["macro avg"]["recall"], 4),
            "f1_macro": round(report["macro avg"]["f1-score"], 4),
            "confusion_matrix": cm,
            "threshold": self.threshold,
            "passed_threshold": accuracy >= self.threshold,
        }

        logger.info(f"Accuracy: {accuracy:.4f} (threshold: {self.threshold})")
        if not self._metrics["passed_threshold"]:
            logger.warning(
                f"Accuracy {accuracy:.4f} is below threshold {self.threshold}. "
                "Pipeline will mark this run as failed."
            )
        return self

    def metrics(self) -> dict:
        """Return computed metrics dict."""
        if not self._metrics:
            raise RuntimeError("Call score() before metrics().")
        return self._metrics

    def assert_threshold(self) -> None:
        """
        Raise an exception if accuracy is below threshold.
        Called in CI/CD to fail the pipeline run automatically.
        """
        if not self._metrics:
            raise RuntimeError("Call score() before assert_threshold().")
        if not self._metrics["passed_threshold"]:
            raise ValueError(
                f"Model accuracy {self._metrics['accuracy']} "
                f"below required threshold {self.threshold}."
            )
        logger.info("Threshold check passed.")
