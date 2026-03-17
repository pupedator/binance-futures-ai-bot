"""
tests/test_indicators.py
-------------------------
Unit tests for TechnicalIndicators and FeatureEngineer.
No API calls required — uses synthetic price data.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from features.indicators import TechnicalIndicators as TI
from features.feature_engineer import FeatureEngineer


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    """Synthetic OHLCV DataFrame with 300 rows."""
    np.random.seed(42)
    n     = 300
    close = 30_000 + np.cumsum(np.random.randn(n) * 100)
    high  = close + np.abs(np.random.randn(n) * 50)
    low   = close - np.abs(np.random.randn(n) * 50)
    open_ = close + np.random.randn(n) * 30
    vol   = np.abs(np.random.randn(n) * 1_000 + 5_000)
    idx   = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


class TestRSI:
    def test_range(self, ohlcv):
        rsi = TI.rsi(ohlcv["close"])
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_length(self, ohlcv):
        assert len(TI.rsi(ohlcv["close"])) == len(ohlcv)


class TestMACD:
    def test_columns(self, ohlcv):
        df = TI.macd(ohlcv["close"])
        assert {"macd", "macd_signal", "macd_hist"}.issubset(df.columns)

    def test_histogram_is_diff(self, ohlcv):
        df = TI.macd(ohlcv["close"])
        diff = (df["macd"] - df["macd_signal"]).dropna()
        hist = df["macd_hist"].dropna()
        pd.testing.assert_series_equal(diff, hist, check_names=False, atol=1e-8)


class TestBollingerBands:
    def test_upper_above_lower(self, ohlcv):
        bb = TI.bollinger_bands(ohlcv["close"])
        valid = bb.dropna()
        assert (valid["bb_upper"] >= valid["bb_lower"]).all()

    def test_mid_between_bands(self, ohlcv):
        bb = TI.bollinger_bands(ohlcv["close"]).dropna()
        assert (bb["bb_mid"] <= bb["bb_upper"]).all()
        assert (bb["bb_mid"] >= bb["bb_lower"]).all()


class TestATR:
    def test_non_negative(self, ohlcv):
        atr = TI.atr(ohlcv["high"], ohlcv["low"], ohlcv["close"])
        assert (atr.dropna() >= 0).all()


class TestOBV:
    def test_length(self, ohlcv):
        obv = TI.obv(ohlcv["close"], ohlcv["volume"])
        assert len(obv) == len(ohlcv)

    def test_monotone_on_up_market(self):
        close = pd.Series([100.0, 101, 102, 103, 104])
        vol   = pd.Series([1000.0] * 5)
        obv   = TI.obv(close, vol)
        assert obv.iloc[-1] > obv.iloc[1]


class TestFeatureEngineer:
    def test_no_nan_after_build(self, ohlcv):
        fe = FeatureEngineer()
        df = fe.build(ohlcv)
        assert not df.isnull().any().any(), "Feature matrix should have no NaN"

    def test_minimum_columns(self, ohlcv):
        fe  = FeatureEngineer()
        df  = fe.build(ohlcv)
        required = {"close", "rsi", "macd", "atr", "volume", "bb_pct_b"}
        assert required.issubset(set(df.columns))

    def test_output_shorter_than_input(self, ohlcv):
        fe  = FeatureEngineer()
        df  = fe.build(ohlcv)
        assert len(df) < len(ohlcv)   # NaN rows dropped at the start
