"""
model.py
Trains a GradientBoostingRegressor to predict F1 race lap times
and evaluates prediction accuracy via MAE.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer
import config

logger = logging.getLogger(__name__)


class F1PodiumPredictor:
    """Gradient Boosting model to predict per-driver average race lap times."""

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=config.N_ESTIMATORS,
            learning_rate=config.LEARNING_RATE,
            max_depth=config.MAX_DEPTH,
            random_state=config.RANDOM_STATE,
        )
        self.imputer = SimpleImputer(strategy="median")
        self.feature_importances_: dict = {}
        self._X_test = None
        self._y_test = None

    def train(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Impute missing values, split data, fit the model, and evaluate.

        Args:
            X: Feature matrix.
            y: Target (mean lap time in seconds).

        Returns:
            dict with keys: mae, feature_importances
        """
        X_imputed = self.imputer.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_imputed, y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
        )
        self._X_test = X_test
        self._y_test = y_test

        logger.info("Training GradientBoostingRegressor…")
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)

        self.feature_importances_ = dict(zip(X.columns, self.model.feature_importances_))
        logger.info(f"Training complete — MAE: {mae:.2f}s")

        return {"mae": round(mae, 2), "feature_importances": self.feature_importances_}

    def predict(self, X: pd.DataFrame = None) -> np.ndarray:
        """
        Generate lap time predictions.

        Args:
            X: Optional new feature matrix. Uses held-out test split if None.

        Returns:
            Array of predicted average lap times (seconds).
        """
        if X is not None:
            X_imputed = self.imputer.transform(X)
            return self.model.predict(X_imputed)
        return self.model.predict(self._X_test)

    def predict_all(self, X: pd.DataFrame) -> np.ndarray:
        """Run inference on the full feature matrix (all drivers)."""
        X_imputed = self.imputer.transform(X)
        return self.model.predict(X_imputed)
