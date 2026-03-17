"""
models/ensemble.py
-------------------
Combines the LSTM deep-learning signal with fast rule-based signals
(RSI, MACD crossover, BB breakout) using a weighted vote.
This hybrid approach is more robust than a single model.

Signal encoding: +1 = bullish, -1 = bearish, 0 = neutral / no signal.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import SIGNAL_THRESHOLD

logger = logging.getLogger(__name__)


@dataclass
class RawSignal:
    name:       str
    direction:  int    # +1 / -1 / 0
    confidence: float  # 0 – 1
    weight:     float  # relative importance


@dataclass
class EnsembleSignal:
    direction:  int    # final vote
    confidence: float  # weighted confidence
    components: List[RawSignal] = field(default_factory=list)


class EnsembleModel:
    """
    Aggregates multiple signal sources into one trading decision.

    Weights (tunable):
        lstm    : 0.50  — AI model (highest trust)
        macd    : 0.20  — momentum cross
        rsi     : 0.15  — mean-reversion filter
        bb      : 0.15  — Bollinger breakout
    """

    _DEFAULT_WEIGHTS = {
        "lstm":  0.50,
        "macd":  0.20,
        "rsi":   0.15,
        "bb":    0.15,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or self._DEFAULT_WEIGHTS
        # Normalise
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}

    def aggregate(self,
                  lstm_direction: int,
                  lstm_confidence: float,
                  feature_row: pd.Series) -> EnsembleSignal:
        """
        Build the final trading signal from the LSTM output and
        rule-based indicators derived from the latest feature row.

        Parameters
        ----------
        lstm_direction   : +1 / -1 from LSTMModel.predict_last
        lstm_confidence  : probability confidence [0, 1]
        feature_row      : single-row pd.Series from FeatureEngineer output
        """
        signals: List[RawSignal] = []

        # ── LSTM ──────────────────────────────────────────────────────────────
        signals.append(RawSignal(
            name="lstm",
            direction=lstm_direction,
            confidence=lstm_confidence,
            weight=self.weights["lstm"],
        ))

        # ── MACD crossover ────────────────────────────────────────────────────
        macd_hist  = feature_row.get("macd_hist", 0)
        macd_cross = feature_row.get("macd_cross", 0)
        macd_dir   = int(np.sign(macd_cross)) if macd_cross != 0 else 0
        macd_conf  = min(abs(macd_hist) / (abs(feature_row.get("close", 1)) * 0.01 + 1e-9), 1.0)
        signals.append(RawSignal(
            name="macd",
            direction=macd_dir,
            confidence=float(np.clip(macd_conf, 0, 1)),
            weight=self.weights["macd"],
        ))

        # ── RSI ───────────────────────────────────────────────────────────────
        rsi = feature_row.get("rsi", 50)
        if rsi <= 30:
            rsi_dir, rsi_conf = 1, (30 - rsi) / 30
        elif rsi >= 70:
            rsi_dir, rsi_conf = -1, (rsi - 70) / 30
        else:
            rsi_dir, rsi_conf = 0, 0.0
        signals.append(RawSignal(
            name="rsi",
            direction=rsi_dir,
            confidence=float(np.clip(rsi_conf, 0, 1)),
            weight=self.weights["rsi"],
        ))

        # ── Bollinger Band breakout ────────────────────────────────────────────
        bb_pct_b = feature_row.get("bb_pct_b", 0.5)
        if bb_pct_b < 0:
            bb_dir, bb_conf = 1, min(abs(bb_pct_b), 1.0)
        elif bb_pct_b > 1:
            bb_dir, bb_conf = -1, min(bb_pct_b - 1, 1.0)
        else:
            bb_dir, bb_conf = 0, 0.0
        signals.append(RawSignal(
            name="bb",
            direction=bb_dir,
            confidence=float(np.clip(bb_conf, 0, 1)),
            weight=self.weights["bb"],
        ))

        return self._vote(signals)

    def _vote(self, signals: List[RawSignal]) -> EnsembleSignal:
        """
        Weighted average vote.
        A signal with direction=0 contributes no directional weight.
        """
        bull_score = 0.0
        bear_score = 0.0
        for s in signals:
            if s.direction == 1:
                bull_score += s.weight * s.confidence
            elif s.direction == -1:
                bear_score += s.weight * s.confidence

        total = bull_score + bear_score
        if total < 1e-9:
            return EnsembleSignal(direction=0, confidence=0.0, components=signals)

        bull_prob = bull_score / total
        bear_prob = bear_score / total

        if bull_prob >= SIGNAL_THRESHOLD:
            return EnsembleSignal(direction=1,  confidence=bull_prob, components=signals)
        elif bear_prob >= SIGNAL_THRESHOLD:
            return EnsembleSignal(direction=-1, confidence=bear_prob, components=signals)
        else:
            return EnsembleSignal(direction=0,  confidence=max(bull_prob, bear_prob),
                                  components=signals)

    def log_signal(self, symbol: str, signal: EnsembleSignal) -> None:
        label = {1: "LONG", -1: "SHORT", 0: "HOLD"}[signal.direction]
        parts = ", ".join(f"{s.name}={s.direction:+d}({s.confidence:.2f})"
                          for s in signal.components)
        logger.info("[%s] Ensemble → %s (conf=%.3f) | %s",
                    symbol, label, signal.confidence, parts)
