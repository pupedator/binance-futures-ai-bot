"""
data/processor.py
-----------------
Cleans raw OHLCV DataFrames and prepares normalised input arrays
ready for feature engineering and model consumption.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Stateful processor: fits scalers on training data, then transforms
    unseen data using the same fitted parameters.
    """

    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._fitted = False

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Forward-fill missing values then drop rows that are still NaN.
        Also ensures columns are float64 and the index is a DatetimeIndex.
        """
        df = df.copy()
        df = df.ffill().dropna()

        # Ensure numeric dtypes
        for col in df.select_dtypes(exclude=[np.number]).columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except Exception:
                df.drop(columns=[col], inplace=True)

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)

        return df

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit the scaler on *df* and return a scaled numpy array.
        Call this once on your training data.
        """
        arr = df.values.astype(np.float64)
        scaled = self.scaler.fit_transform(arr)
        self._fitted = True
        logger.debug("DataProcessor: fitted scaler on shape %s", arr.shape)
        return scaled

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform *df* using the already-fitted scaler."""
        if not self._fitted:
            raise RuntimeError("Scaler not fitted yet. Call fit_transform first.")
        arr = df.values.astype(np.float64)
        return self.scaler.transform(arr)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """Reverse the scaling of an array (same number of features)."""
        return self.scaler.inverse_transform(arr)

    def create_sequences(self, scaled_arr: np.ndarray,
                         seq_len: int, horizon: int = 1):
        """
        Sliding-window segmentation for supervised learning.

        Parameters
        ----------
        scaled_arr : 2-D array of shape (T, F)
        seq_len    : look-back window (number of time steps)
        horizon    : prediction horizon (candles ahead)

        Returns
        -------
        X : (N, seq_len, F)  — input sequences
        y : (N,)             — binary labels (1 = price up, 0 = price down)
                               using the *close* column (assumed index 3 in OHLCV)
        """
        close_idx = 3  # 0=open, 1=high, 2=low, 3=close
        X, y = [], []
        for i in range(seq_len, len(scaled_arr) - horizon + 1):
            X.append(scaled_arr[i - seq_len: i])
            future_close  = scaled_arr[i + horizon - 1, close_idx]
            current_close = scaled_arr[i - 1, close_idx]
            y.append(1 if future_close > current_close else 0)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def train_test_split(self, X: np.ndarray, y: np.ndarray,
                         test_ratio: float = 0.2):
        """Chronological (non-shuffled) train / test split."""
        split = int(len(X) * (1 - test_ratio))
        return X[:split], X[split:], y[:split], y[split:]
