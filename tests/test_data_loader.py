"""Tests for DataLoader class."""

import pytest
import numpy as np
from src.data_loader import DataLoader


@pytest.fixture
def loaded_loader():
    loader = DataLoader(test_size=0.2, random_state=42)
    loader.load()
    return loader


def test_load_returns_self(loaded_loader):
    assert isinstance(loaded_loader, DataLoader)


def test_data_shape(loaded_loader):
    assert loaded_loader.data.shape == (150, 4)
    assert loaded_loader.target.shape == (150,)


def test_feature_names_present(loaded_loader):
    assert len(loaded_loader.feature_names) == 4


def test_target_names_present(loaded_loader):
    assert len(loaded_loader.target_names) == 3


def test_split_sizes(loaded_loader):
    X_train, X_test, y_train, y_test = loaded_loader.split()
    assert len(X_train) == 120
    assert len(X_test) == 30


def test_split_no_overlap(loaded_loader):
    X_train, X_test, _, _ = loaded_loader.split()
    # No row should appear in both train and test
    train_set = set(map(tuple, X_train.tolist()))
    test_set = set(map(tuple, X_test.tolist()))
    assert train_set.isdisjoint(test_set)


def test_split_raises_before_load():
    loader = DataLoader()
    with pytest.raises(RuntimeError, match="load()"):
        loader.split()


def test_metadata_keys(loaded_loader):
    meta = loaded_loader.get_metadata()
    for key in ("num_samples", "num_features", "feature_names", "target_names", "test_size"):
        assert key in meta
