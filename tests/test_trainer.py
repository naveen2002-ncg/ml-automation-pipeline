"""Tests for ModelTrainer class."""

import os
import pytest
from src.data_loader import DataLoader
from src.model_trainer import ModelTrainer


@pytest.fixture
def train_data():
    loader = DataLoader(test_size=0.2, random_state=42)
    return loader.load().split()


@pytest.fixture
def trained_trainer(train_data):
    X_train, _, y_train, _ = train_data
    trainer = ModelTrainer(n_estimators=10, random_state=42)
    trainer.train(X_train, y_train)
    return trainer


def test_train_sets_model(trained_trainer):
    assert trained_trainer.model is not None


def test_training_time_recorded(trained_trainer):
    assert trained_trainer.training_time > 0


def test_save_creates_file(trained_trainer, tmp_path):
    path = str(tmp_path / "model.pkl")
    saved = trained_trainer.save(path)
    assert os.path.exists(saved)


def test_load_returns_model(trained_trainer, tmp_path):
    path = str(tmp_path / "model.pkl")
    trained_trainer.save(path)
    model = ModelTrainer.load(path)
    assert hasattr(model, "predict")


def test_save_raises_before_train():
    trainer = ModelTrainer()
    with pytest.raises(RuntimeError, match="train()"):
        trainer.save("results/model.pkl")


def test_metadata_keys(trained_trainer):
    meta = trained_trainer.get_metadata()
    for key in ("algorithm", "n_estimators", "training_time_seconds"):
        assert key in meta
