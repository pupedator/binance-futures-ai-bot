"""
tests/test_claude_trader.py
----------------------------
Unit tests for ClaudeTrader.
Uses unittest.mock to patch the Anthropic client — no real API calls.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from models.claude_trader import (
    ClaudeTrader,
    TradingDecision,
    _direction_int,
    _hold_decision,
    _build_prompt,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def feature_row() -> pd.Series:
    return pd.Series({
        "close": 42_000.0,
        "atr": 800.0,
        "atr_pct": 0.019,
        "rsi": 55.0,
        "macd": 0.003,
        "macd_signal": 0.001,
        "macd_hist": 0.002,
        "bb_pct_b": 0.6,
        "bb_bandwidth": 0.04,
        "stoch_k": 60.0,
        "stoch_d": 55.0,
        "volume_ratio": 1.2,
        "ema_9": 41_800.0,
        "ema_21": 41_500.0,
        "ema_50": 40_000.0,
        "ema_200": 38_000.0,
        "ret_1": 0.005,
        "ret_3": 0.012,
        "ret_6": 0.020,
        "ret_12": 0.030,
        "ret_24": 0.045,
        "hist_vol_24": 0.03,
        "hist_vol_72": 0.025,
    })


def _mock_decision(direction: str, confidence: float) -> TradingDecision:
    return TradingDecision(
        direction=direction,
        confidence=confidence,
        reasoning="Mock reasoning.",
        key_factors=["RSI neutral", "MACD bullish"],
        risk_notes="Mock risk note.",
    )


def _make_mock_stream(decision: TradingDecision):
    """Build a mock context manager that .get_final_message() returns."""
    final_msg = MagicMock()
    text_block = MagicMock()
    text_block.text = json.dumps(decision.model_dump())
    final_msg.content = [text_block]

    stream_cm = MagicMock()
    stream_cm.__enter__ = MagicMock(return_value=stream_cm)
    stream_cm.__exit__ = MagicMock(return_value=False)
    stream_cm.get_final_message = MagicMock(return_value=final_msg)
    return stream_cm


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestHelpers:
    def test_direction_int_long(self):
        assert _direction_int("LONG")  ==  1

    def test_direction_int_short(self):
        assert _direction_int("SHORT") == -1

    def test_direction_int_hold(self):
        assert _direction_int("HOLD")  ==  0

    def test_direction_int_unknown(self):
        assert _direction_int("BLAH")  ==  0

    def test_hold_decision(self):
        d = _hold_decision("test reason")
        assert d.direction  == "HOLD"
        assert d.confidence == 0.0

    def test_build_prompt_contains_symbol(self, feature_row):
        prompt = _build_prompt("BTCUSDT", feature_row, candles=None)
        assert "BTCUSDT" in prompt

    def test_build_prompt_contains_rsi(self, feature_row):
        prompt = _build_prompt("BTCUSDT", feature_row, candles=None)
        assert "RSI" in prompt

    def test_build_prompt_with_candles(self, feature_row):
        candles = pd.DataFrame(
            {"open": [100]*5, "high": [110]*5, "low": [90]*5,
             "close": [105]*5, "volume": [1000]*5},
            index=pd.date_range("2024-01-01", periods=5, freq="1h"),
        )
        prompt = _build_prompt("ETHUSDT", feature_row, candles)
        assert "Recent Price Action" in prompt


class TestClaudeTrader:

    @patch("models.claude_trader.Anthropic")
    def test_init_requires_api_key(self, mock_anthropic):
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            ClaudeTrader(api_key="")

    @patch("models.claude_trader.Anthropic")
    def test_predict_last_long(self, mock_anthropic, feature_row):
        trader = ClaudeTrader(api_key="test-key")
        decision = _mock_decision("LONG", 0.75)
        trader.client.messages.stream = MagicMock(
            return_value=_make_mock_stream(decision)
        )
        direction, confidence = trader.predict_last(
            np.zeros((1, 60, 10)), symbol="BTCUSDT", feature_row=feature_row
        )
        assert direction  ==  1
        assert confidence == 0.75

    @patch("models.claude_trader.Anthropic")
    def test_predict_last_short(self, mock_anthropic, feature_row):
        trader = ClaudeTrader(api_key="test-key")
        decision = _mock_decision("SHORT", 0.80)
        trader.client.messages.stream = MagicMock(
            return_value=_make_mock_stream(decision)
        )
        direction, confidence = trader.predict_last(
            np.zeros((1, 60, 10)), symbol="ETHUSDT", feature_row=feature_row
        )
        assert direction  == -1
        assert confidence == 0.80

    @patch("models.claude_trader.Anthropic")
    def test_predict_last_no_feature_row(self, mock_anthropic):
        trader = ClaudeTrader(api_key="test-key")
        direction, confidence = trader.predict_last(np.zeros((1, 60, 10)))
        assert direction  == 0
        assert confidence == 0.0

    @patch("models.claude_trader.Anthropic")
    def test_analyse_full_returns_decision(self, mock_anthropic, feature_row):
        trader = ClaudeTrader(api_key="test-key")
        decision = _mock_decision("LONG", 0.70)
        trader.client.messages.stream = MagicMock(
            return_value=_make_mock_stream(decision)
        )
        n = 300
        df_feat = pd.DataFrame(
            {col: [feature_row.get(col, 0)] * n for col in feature_row.index},
        )
        df_raw = pd.DataFrame(
            {"open": [100]*n, "high": [110]*n, "low": [90]*n,
             "close": [105]*n, "volume": [1000]*n},
        )
        result = trader.analyse_full("BTCUSDT", df_feat, df_raw)
        assert isinstance(result, TradingDecision)
        assert result.direction == "LONG"

    @patch("models.claude_trader.Anthropic")
    def test_api_error_returns_hold(self, mock_anthropic, feature_row):
        import anthropic as ant
        trader = ClaudeTrader(api_key="test-key")
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.headers = {}
        trader.client.messages.stream = MagicMock(
            side_effect=ant.BadRequestError(
                message="bad", response=mock_response, body=None
            )
        )
        direction, confidence = trader.predict_last(
            np.zeros((1, 60, 10)), symbol="BTCUSDT", feature_row=feature_row
        )
        assert direction  == 0
        assert confidence == 0.0
