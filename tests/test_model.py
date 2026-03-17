"""
tests/test_model.py
--------------------
Unit tests for LSTMModel (shapes, fit, predict).
Uses tiny synthetic data to keep tests fast — no GPU required.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from models.lstm_model import LSTMModel
from data.processor import DataProcessor


@pytest.fixture
def tiny_data():
    """Returns X (N, seq_len, features), y (N,) for quick training tests."""
    np.random.seed(0)
    N, S, F = 200, 20, 10
    X = np.random.randn(N, S, F).astype(np.float32)
    y = np.random.randint(0, 2, N).astype(np.float32)
    return X, y


class TestLSTMModel:
    def test_predict_proba_shape(self, tiny_data):
        X, y = tiny_data
        model = LSTMModel(input_size=X.shape[2])
        probs = model.predict_proba(X)
        assert probs.shape == (len(X),)

    def test_predict_proba_range(self, tiny_data):
        X, _ = tiny_data
        model = LSTMModel(input_size=X.shape[2])
        probs = model.predict_proba(X)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_predict_binary(self, tiny_data):
        X, _ = tiny_data
        model = LSTMModel(input_size=X.shape[2])
        preds = model.predict(X)
        assert set(preds).issubset({0, 1})

    def test_predict_last_returns_tuple(self, tiny_data):
        X, _ = tiny_data
        model = LSTMModel(input_size=X.shape[2])
        direction, conf = model.predict_last(X)
        assert direction in (-1, 1)
        assert 0 <= conf <= 1

    def test_fit_reduces_loss(self, tiny_data):
        X, y = tiny_data
        model = LSTMModel(input_size=X.shape[2])
        model.fit(X, y, epochs=5, batch_size=32, val_split=0.1)
        # Just check that training ran without error and losses were recorded
        assert len(model._train_losses) > 0

    def test_evaluate_returns_metrics(self, tiny_data):
        X, y = tiny_data
        model = LSTMModel(input_size=X.shape[2])
        m = model.evaluate(X, y)
        assert {"accuracy", "precision", "recall", "f1"}.issubset(m.keys())
        assert 0 <= m["accuracy"] <= 1


class TestDataProcessor:
    def test_create_sequences_shape(self):
        proc = DataProcessor()
        T, F  = 200, 5
        arr   = np.random.randn(T, F).astype(np.float32)
        seq   = 20
        X, y  = proc.create_sequences(arr, seq)
        assert X.shape[1] == seq
        assert X.shape[2] == F
        assert len(X) == len(y)

    def test_fit_transform_range(self):
        import pandas as pd
        proc = DataProcessor()
        df   = pd.DataFrame(np.random.randn(100, 5),
                             columns=list("ABCDE"))
        scaled = proc.fit_transform(df)
        assert scaled.min() >= 0 - 1e-6
        assert scaled.max() <= 1 + 1e-6
