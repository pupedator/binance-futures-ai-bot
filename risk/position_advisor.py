"""
risk/position_advisor.py
-------------------------
Uses Claude to adaptively set MAX_OPEN_POSITIONS, RISK_PER_TRADE_PCT,
and leverage based on current account equity.

Design
------
- Called once on startup and whenever equity shifts by ≥ 10 %.
- Tiny prompt + tiny JSON response → costs ~$0.001 per call (Haiku).
- Falls back to a hardcoded equity-tier table if Claude is unavailable.
- Result is cached; RiskManager reads it each iteration for free.
"""

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# ── Hardcoded fallback tiers (used when Claude is unavailable) ────────────────

def _fallback(equity: float) -> dict:
    """Formula-based defaults when Claude API is not available."""
    if equity < 30:
        return {"max_positions": 1, "risk_pct": 0.04, "leverage": 10,
                "reasoning": "Fallback: equity < $30 — single micro-position, 10x leverage to meet lot minimums."}
    if equity < 100:
        return {"max_positions": 1, "risk_pct": 0.03, "leverage": 10,
                "reasoning": "Fallback: equity $30–$100 — single position, conservative risk."}
    if equity < 300:
        return {"max_positions": 2, "risk_pct": 0.025, "leverage": 7,
                "reasoning": "Fallback: equity $100–$300 — two positions allowed."}
    if equity < 1000:
        return {"max_positions": 3, "risk_pct": 0.02, "leverage": 5,
                "reasoning": "Fallback: equity $300–$1000 — standard 3-position setup."}
    if equity < 5000:
        return {"max_positions": 4, "risk_pct": 0.015, "leverage": 3,
                "reasoning": "Fallback: equity $1k–$5k — diversified, lower leverage."}
    return {"max_positions": 5, "risk_pct": 0.01, "leverage": 2,
            "reasoning": "Fallback: equity > $5k — broad diversification, minimal leverage."}


class PositionAdvisor:
    """
    Asks Claude to recommend MAX_OPEN_POSITIONS, RISK_PER_TRADE_PCT, and
    leverage for the current equity level.

    Usage
    -----
        advisor = PositionAdvisor(api_key="sk-ant-...")
        rec = advisor.get_recommendation(equity=20.0)
        print(rec["max_positions"], rec["risk_pct"], rec["leverage"])
    """

    # Re-ask Claude when equity moves by this fraction
    READVISE_THRESHOLD = 0.10   # 10 % change

    def __init__(self, api_key: str = ""):
        self._api_key       = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._last_equity   : Optional[float] = None
        self._cached_advice : Optional[dict]  = None

    # ──────────────────────────────────────────────────────────────────────────

    def get_recommendation(self, equity: float,
                           daily_pnl_pct: float = 0.0,
                           drawdown_pct: float  = 0.0,
                           open_positions: int  = 0) -> dict:
        """
        Return a dict with keys:
            max_positions : int
            risk_pct      : float   (e.g. 0.03 = 3 %)
            leverage      : int
            reasoning     : str
        """
        # Return cache if equity hasn't changed significantly
        if (self._cached_advice is not None
                and self._last_equity is not None
                and abs(equity - self._last_equity) / max(self._last_equity, 1)
                    < self.READVISE_THRESHOLD):
            return self._cached_advice

        advice = self._ask_claude(equity, daily_pnl_pct, drawdown_pct, open_positions)
        self._cached_advice = advice
        self._last_equity   = equity
        return advice

    # ──────────────────────────────────────────────────────────────────────────

    def _ask_claude(self, equity: float,
                    daily_pnl_pct: float,
                    drawdown_pct: float,
                    open_positions: int) -> dict:
        if not self._api_key:
            logger.debug("PositionAdvisor: no API key — using fallback tiers")
            return _fallback(equity)

        # For small accounts the formula table is accurate enough — skip Claude
        if equity < 500:
            logger.debug("PositionAdvisor: equity=%.2f < $500 — using fallback (no API call)", equity)
            return _fallback(equity)

        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self._api_key)

            prompt = f"""You are a risk manager for a Binance USDT-M futures account.

Account snapshot:
- Equity        : ${equity:.2f} USDT
- Daily PnL     : {daily_pnl_pct * 100:+.1f}%
- Drawdown      : {drawdown_pct * 100:.1f}% from peak
- Open positions: {open_positions}

Exchange constraints:
- Minimum notional per order: ~$5 USDT (most altcoins)
- Leverage range: 1x – 20x (higher leverage → smaller required margin)
- Stop-loss is placed at ATR × 2 from entry
- Risk per trade = equity × risk_pct (capped so required margin ≤ 90% of equity)

Your job: recommend the optimal position sizing for this account RIGHT NOW.
Rules:
1. max_positions × required_margin_per_trade must fit within equity.
2. risk_pct × leverage / (ATR_ratio ~0.015) gives approximate qty. Ensure it meets min notional.
3. After a drawdown > 5%, reduce max_positions. After > 10%, set max_positions=1.
4. Leverage should be higher for small accounts (to meet min lot sizes) but never reckless.
5. Typical ATR is 1–2% of price. Stop distance = price × 0.015. Margin per trade ≈ (equity × risk_pct × leverage) / (price × 0.015) × price / leverage = equity × risk_pct / 0.015.

Respond ONLY with valid JSON, no markdown:
{{"max_positions": <int 1-5>, "risk_pct": <float 0.01-0.05>, "leverage": <int 3-20>, "reasoning": "<one sentence>"}}"""

            response = client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )

            text = response.content[0].text.strip()
            # Strip markdown fences if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]

            data = json.loads(text)

            # Validate and clamp
            advice = {
                "max_positions": max(1, min(5,  int(data["max_positions"]))),
                "risk_pct":      max(0.01, min(0.05, float(data["risk_pct"]))),
                "leverage":      max(3,    min(20,   int(data["leverage"]))),
                "reasoning":     str(data.get("reasoning", "")),
            }
            logger.info(
                "PositionAdvisor: equity=%.2f → max_pos=%d  risk=%.1f%%  lev=%dx | %s",
                equity, advice["max_positions"],
                advice["risk_pct"] * 100, advice["leverage"],
                advice["reasoning"],
            )
            return advice

        except Exception as exc:
            logger.warning("PositionAdvisor Claude call failed (%s) — using fallback", exc)
            return _fallback(equity)
