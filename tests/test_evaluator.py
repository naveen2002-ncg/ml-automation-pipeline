"""Tests for Evaluator class."""

import pytest
from src.data_loader import DataLoader
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator


@pytest.fixture
def pipeline():
    loader = DataLoader(test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test = loader.load().split()
    trainer = ModelTrainer(n_estimators=50, random_state=42)
    trainer.train(X_train, y_train)
    return trainer.model, X_test, y_test


def test_score_returns_self(pipeline):
    model, X_test, y_test = pipeline
    ev = Evaluator()
    result = ev.score(model, X_test, y_test)
    assert isinstance(result, Evaluator)


def test_metrics_has_required_keys(pipeline):
    model, X_test, y_test = pipeline
    ev = Evaluator()
    ev.score(model, X_test, y_test)
    metrics = ev.metrics()
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "passed_threshold"):
        assert key in metrics


def test_accuracy_above_threshold(pipeline):
    model, X_test, y_test = pipeline
    ev = Evaluator(threshold=0.85)
    ev.score(model, X_test, y_test)
    assert ev.metrics()["accuracy"] >= 0.85


def test_threshold_pass_does_not_raise(pipeline):
    model, X_test, y_test = pipeline
    ev = Evaluator(threshold=0.5)
    ev.score(model, X_test, y_test)
    ev.assert_threshold()  # should not raise


def test_threshold_fail_raises(pipeline):
    model, X_test, y_test = pipeline
    ev = Evaluator(threshold=1.01)  # impossible threshold
    ev.score(model, X_test, y_test)
    with pytest.raises(ValueError, match="threshold"):
        ev.assert_threshold()


def test_metrics_raises_before_score():
    ev = Evaluator()
    with pytest.raises(RuntimeError, match="score()"):
        ev.metrics()
