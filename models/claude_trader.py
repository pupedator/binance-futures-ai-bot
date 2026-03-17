"""
models/claude_trader.py
------------------------
Claude as the trading brain. No LSTM, no training.
Reads indicators → reasons → returns a structured JSON decision.

System prompt is prompt-cached so it's only charged once per ~5min window.
"""

import json
import logging
import os
from typing import List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

import anthropic
from anthropic import Anthropic

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")


class TradingDecision(BaseModel):
    direction:   str   = Field(description="LONG, SHORT, or HOLD")
    confidence:  float = Field(ge=0.0, le=1.0, description="0=no conviction, 1=max conviction")
    reasoning:   str   = Field(description="Step-by-step explanation")
    key_factors: List[str] = Field(description="Top 3-5 indicators that drove the call")
    risk_notes:  str   = Field(description="What would invalidate this signal")


_SYSTEM_PROMPT = """\
You are a disciplined crypto swing trading analyst. Capital preservation is \
priority one, profit second. You work on 4-hour candles and only call LONG or \
SHORT when multiple criteria clearly agree.

## Account context
Small account (~$50 USDT). Every losing trade hurts. No revenge trading, no \
FOMO, no chasing moves that already happened.

## Decision rules

LONG — need 3+ of 5:
1. Price above EMA200 (uptrend)
2. RSI 30-45 (oversold bounce) or crossing above 50 with momentum
3. MACD histogram turning positive, line above signal
4. Volume ≥ 1.5× 20-period average
5. Price pulling back to support / EMA level (not chasing a spike)

SHORT — need 3+ of 5:
1. Price below EMA200 (downtrend)
2. RSI 55-70 (overbought rollover) or crossing below 50
3. MACD histogram turning negative
4. Above-average volume on down moves
5. Price rejected at resistance / EMA

Always HOLD if:
- Moved >8% in 24h in the trade direction (chasing)
- RSI >72 for LONG or <28 for SHORT
- BB%B >0.92 for LONG or <0.08 for SHORT
- Volume ratio <0.7
- Fewer than 3 criteria met
- BTC is below 4H EMA200 and you're being asked about an alt LONG

## Confidence calibration
0.80-1.00 = 4-5 criteria met, strong momentum, clean structure
0.68-0.79 = 3 criteria met + one confirming sign
< 0.68    = not enough → set direction to HOLD
"""


class ClaudeTrader:

    def __init__(self, api_key: str = ANTHROPIC_API_KEY, model: str = "claude-haiku-4-5"):
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. Copy .env.example → .env and add your key."
            )
        self.client = Anthropic(api_key=api_key)
        self.model  = model
        logger.info("ClaudeTrader ready (model=%s)", model)

    def analyse_full(self, symbol: str, df_features: pd.DataFrame,
                     df_raw: pd.DataFrame) -> TradingDecision:
        row     = df_features.iloc[-1]
        candles = df_raw.tail(30)
        return self._call(symbol, row, candles)

    def predict_batch_sampled(self, df_features: pd.DataFrame, symbol: str,
                              sample_every: int = 24) -> list:
        """For backtesting — Claude calls at every N rows to keep costs down."""
        results = []
        indices = list(range(0, len(df_features), sample_every))
        logger.info("Batch: %d calls for %s", len(indices), symbol)
        for idx in indices:
            row = df_features.iloc[idx]
            try:
                dec = self._call(symbol, row, candles=None)
                direction = {"LONG": 1, "SHORT": -1, "HOLD": 0}.get(dec.direction.upper(), 0)
                results.append((idx, direction, dec.confidence))
            except Exception as e:
                logger.warning("Batch idx %d failed: %s", idx, e)
                results.append((idx, 0, 0.0))
        return results

    def _call(self, symbol: str, row: pd.Series,
              candles: Optional[pd.DataFrame]) -> TradingDecision:
        prompt = _build_prompt(symbol, row, candles)
        prompt += (
            "\n\nReply with ONLY valid JSON, no markdown:\n"
            '{"direction":"LONG|SHORT|HOLD","confidence":0.0,'
            '"reasoning":"...","key_factors":["..."],"risk_notes":"..."}'
        )

        try:
            with self.client.messages.stream(
                model=self.model,
                max_tokens=2000,
                system=[{"type": "text", "text": _SYSTEM_PROMPT,
                          "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                final = stream.get_final_message()
        except anthropic.BadRequestError as e:
            logger.error("Claude bad request %s: %s", symbol, e)
            return _hold(f"Bad request: {e}")
        except anthropic.RateLimitError:
            logger.warning("Claude rate limited — HOLD for %s", symbol)
            return _hold("Rate limited")
        except Exception as e:
            logger.error("Claude call failed %s: %s", symbol, e)
            return _hold(str(e))

        # thinking blocks come first, actual JSON is in the last text block
        text = ""
        for block in final.content:
            if hasattr(block, "text"):
                text = block.text

        try:
            clean = text.strip()
            if clean.startswith("```"):
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            data = json.loads(clean)
            dec  = TradingDecision(**data)
        except Exception as e:
            logger.error("Parse failed %s: %s | raw: %s", symbol, e, text[:200])
            return _hold("Parse error")

        logger.info("[%s] Claude → %s (%.3f) | %s",
                    symbol, dec.direction, dec.confidence, dec.reasoning[:100])
        return dec


def _hold(reason: str) -> TradingDecision:
    return TradingDecision(
        direction="HOLD", confidence=0.0,
        reasoning=reason, key_factors=[],
        risk_notes="Signal unavailable — defaulting to HOLD.",
    )


def _build_prompt(symbol: str, row: pd.Series,
                  candles: Optional[pd.DataFrame]) -> str:
    price  = row.get("close",       0)
    atr    = row.get("atr",         0)
    rsi    = row.get("rsi",        50)
    macd   = row.get("macd",        0)
    macd_s = row.get("macd_signal", 0)
    macd_h = row.get("macd_hist",   0)
    bb_pct = row.get("bb_pct_b",  0.5)
    bb_bw  = row.get("bb_bandwidth", 0)
    stoch_k = row.get("stoch_k", 50)
    stoch_d = row.get("stoch_d", 50)
    vol_r  = row.get("volume_ratio", 1.0)
    er     = row.get("efficiency_ratio", 0.3)
    adx    = row.get("adx", 25)

    rsi_lbl = "OVERBOUGHT" if rsi > 70 else "OVERSOLD" if rsi < 30 else "neutral"
    vol_lbl = "HIGH" if vol_r > 1.5 else "LOW" if vol_r < 0.7 else "normal"

    lines = [
        f"# {symbol} — 4H Signal Analysis",
        "",
        f"Price: {price:,.4f} USDT | ATR: {atr:.4f} ({row.get('atr_pct',0)*100:.2f}%)",
        f"RSI(14): {rsi:.1f} [{rsi_lbl}] | Stoch: {stoch_k:.1f}/{stoch_d:.1f}",
        f"MACD: {macd:.6f} | Signal: {macd_s:.6f} | Hist: {macd_h:.6f} ({'BULL' if macd_h > 0 else 'BEAR'})",
        f"BB%B: {bb_pct:.3f} | BB Width: {bb_bw:.4f} ({'expanding' if bb_bw > 0.05 else 'contracting'})",
        f"Volume ratio: {vol_r:.2f}x [{vol_lbl}]",
        f"ADX: {adx:.1f} | Efficiency Ratio: {er:.2f}",
        "",
        "## EMA Structure",
    ]

    for p in [9, 21, 50, 200]:
        v = row.get(f"ema_{p}")
        if v and v > 0:
            diff = (price / v - 1) * 100
            lines.append(f"  EMA{p}: {v:,.4f}  ({diff:+.2f}%)")

    lines += ["", "## Returns"]
    for p in [1, 3, 6, 12, 24]:
        r = row.get(f"ret_{p}")
        if r is not None:
            lines.append(f"  {p}h: {r*100:+.2f}%")

    hv24 = row.get("hist_vol_24")
    hv72 = row.get("hist_vol_72")
    if hv24 is not None:
        lines += ["", f"Realized vol: 24h={hv24*100:.2f}%  72h={hv72*100:.2f}%" if hv72 else
                  f"Realized vol 24h: {hv24*100:.2f}%"]

    if candles is not None and len(candles) > 0:
        lines += ["", "## Last 20 candles",
                  "| Time                | Open     | High     | Low      | Close    | Vol      |",
                  "|---------------------|----------|----------|----------|----------|----------|"]
        for ts, c in candles.tail(20).iterrows():
            lines.append(f"| {str(ts)[:19]} | {c['open']:8.2f} | {c['high']:8.2f} "
                         f"| {c['low']:8.2f} | {c['close']:8.2f} | {c['volume']:8.0f} |")

    # flag chasing risk
    ret_24 = row.get("ret_24", row.get("ret_24h"))
    if ret_24 is not None:
        if ret_24 > 0.08:
            lines.append(f"\n⚠️ UP {ret_24*100:.1f}% in 24h — LONG entries likely overextended")
        elif ret_24 < -0.08:
            lines.append(f"\n⚠️ DOWN {abs(ret_24)*100:.1f}% in 24h — SHORT may be exhausted")

    lines += [
        "",
        "Check: 3+ criteria met? Capital preservation first. Confidence <0.68 → HOLD.",
    ]
    return "\n".join(lines)
