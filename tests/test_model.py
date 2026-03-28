"""Tests for F1PodiumPredictor."""

import pytest
import numpy as np
import pandas as pd
from src.model import F1PodiumPredictor
import config


def make_synthetic_data(n: int = 30) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "QualifyingTime": rng.uniform(69, 73, n),
            "RainProbability": rng.uniform(0, 1, n),
            "Temperature": rng.uniform(15, 30, n),
            "TeamPerformanceScore": rng.uniform(0, 1, n),
            "CleanAirRacePace (s)": rng.uniform(92, 96, n),
            "AveragePositionChange": rng.uniform(-2, 2, n),
        }
    )
    y = pd.Series(rng.uniform(83, 90, n), name="LapTime (s)")
    return X, y


def test_train_returns_mae_and_importances():
    X, y = make_synthetic_data()
    predictor = F1PodiumPredictor()
    metrics = predictor.train(X, y)
    assert "mae" in metrics
    assert "feature_importances" in metrics
    assert isinstance(metrics["mae"], float)
    assert len(metrics["feature_importances"]) == len(config.FEATURES)


def test_predict_all_returns_correct_length():
    X, y = make_synthetic_data(30)
    predictor = F1PodiumPredictor()
    predictor.train(X, y)
    preds = predictor.predict_all(X)
    assert isinstance(preds, np.ndarray)
    assert len(preds) == len(X)


def test_predictions_are_in_reasonable_range():
    X, y = make_synthetic_data(40)
    predictor = F1PodiumPredictor()
    predictor.train(X, y)
    preds = predictor.predict_all(X)
    # Predictions should be plausible F1 lap times
    assert preds.min() > 50
    assert preds.max() < 150


def test_mae_is_non_negative():
    X, y = make_synthetic_data(30)
    predictor = F1PodiumPredictor()
    metrics = predictor.train(X, y)
    assert metrics["mae"] >= 0
