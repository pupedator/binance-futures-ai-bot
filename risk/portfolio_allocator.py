"""
risk/portfolio_allocator.py
----------------------------
Claude looks at your exact equity + the list of screened opportunities
and decides EXACTLY how to split the money:

  "You have $80.  Buy $35 of SOLUSDT LONG at 5x and $30 of ETHUSDT LONG
   at 4x.  Keep $15 as buffer."

Returns a list of AllocationDecision objects that OrderManager can
execute directly — no formula guessing, no fixed risk%.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AllocationDecision:
    symbol:          str
    direction:       int     # +1 LONG  /  -1 SHORT
    usdt_allocation: float   # margin USDT to post
    leverage:        int
    reasoning:       str
    entry_price:     float   = 0.0
    atr:             float   = 0.0
    confidence:      float   = 0.5


class PortfolioAllocator:
    """
    One Claude call → full portfolio allocation for the current equity.

    The response is cached for CACHE_TTL seconds so the same decision
    isn't re-queried on every 30-second tick.
    """

    CACHE_TTL = 300   # 5 min — re-allocate when market changes or equity shifts

    def __init__(self, api_key: str = ""):
        self._api_key    = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._cache_ts   : float         = 0.0
        self._cache_key  : str           = ""
        self._cached     : List[AllocationDecision] = []

    # ──────────────────────────────────────────────────────────────────────────

    def allocate(
        self,
        equity:            float,
        available_balance: float,
        candidate_signals: list,          # list of TradingSignal
        open_symbols:      List[str],
    ) -> List[AllocationDecision]:
        """
        Main entry point.

        Parameters
        ----------
        equity            : total wallet balance (USDT)
        available_balance : free margin not locked in existing positions
        candidate_signals : signals from scan_and_rank() — already filtered LONG/SHORT
        open_symbols      : symbols with existing open positions (skip these)

        Returns
        -------
        List[AllocationDecision] — what to buy/sell and for how much.
        """
        # Filter out symbols already open
        signals = [s for s in candidate_signals if s.symbol not in open_symbols]

        if not signals:
            return []

        # Build a cache key from equity + top symbols so we re-ask when things change
        top_syms = ",".join(s.symbol for s in signals[:8])
        cache_key = f"{available_balance:.1f}|{top_syms}"

        if (cache_key == self._cache_key
                and time.time() - self._cache_ts < self.CACHE_TTL):
            logger.debug("PortfolioAllocator: cache hit")
            return self._cached

        decisions = self._ask_claude(equity, available_balance, signals)
        self._cached   = decisions
        self._cache_ts = time.time()
        self._cache_key = cache_key
        return decisions

    # ──────────────────────────────────────────────────────────────────────────

    def _ask_claude(
        self,
        equity:            float,
        available_balance: float,
        signals:           list,
    ) -> List[AllocationDecision]:

        if not self._api_key:
            logger.warning("PortfolioAllocator: no API key — using simple single-best fallback")
            return self._simple_fallback(available_balance, signals)

        # Build the signal table for the prompt
        rows = []
        for i, s in enumerate(signals[:10], 1):
            rows.append(
                f"{i}. {s.symbol} {s.side}  "
                f"conf={s.confidence:.2f}  price={s.entry_price:.4f}  "
                f"ATR={s.atr:.4f}  | {s.reasoning[:80]}"
            )
        signal_table = "\n".join(rows) if rows else "No signals available."

        prompt = f"""You are managing a Binance USDT-M futures account.

ACCOUNT
  Total equity      : ${equity:.2f} USDT
  Available balance : ${available_balance:.2f} USDT  (rest is locked in existing positions)

EXCHANGE RULES
  • Minimum order notional : $5 USDT
  • Always keep ≥ $5 as a fee/slippage buffer (never allocate 100%)
  • Leverage 3x–20x per position (higher leverage = smaller margin requirement)
  • For tiny accounts (<$30 free) use higher leverage (8–15x) so qty meets minimums
  • Stop-loss is placed 2×ATR from entry; take-profit is 3×ATR from entry

SCREENED OPPORTUNITIES (already confirmed by technical analysis, sorted by confidence):
{signal_table}

YOUR JOB
Decide how to deploy the ${available_balance:.2f} available right now.
Think about:
  1. How many positions (1–3 for small accounts, up to 5 for large)
  2. Which symbols offer the best risk/reward
  3. How to split the money (higher confidence → bigger allocation)
  4. What leverage to use per position so required margin fits

RESPOND with ONLY a JSON array — no text, no markdown:
[
  {{
    "symbol": "SOLUSDT",
    "direction": "LONG",
    "usdt_allocation": 30.0,
    "leverage": 5,
    "reasoning": "one sentence"
  }}
]

If nothing is worth trading right now, respond with an empty array: []
The sum of all usdt_allocation values must be ≤ {available_balance * 0.90:.2f} (90% of available)."""

        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self._api_key)

            response = client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}],
            )

            text = response.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()

            raw = json.loads(text)
            if not isinstance(raw, list):
                raise ValueError("Expected JSON array")

            decisions = []
            total_alloc = 0.0
            dir_map = {"LONG": 1, "SHORT": -1}

            for item in raw:
                sym   = item["symbol"]
                direc = dir_map.get(str(item["direction"]).upper(), 0)
                alloc = float(item["usdt_allocation"])
                lev   = max(1, min(20, int(item["leverage"])))
                reason = str(item.get("reasoning", ""))

                if direc == 0 or alloc <= 0:
                    continue
                if total_alloc + alloc > available_balance * 0.95:
                    logger.warning("Allocator: skipping %s — would exceed available balance", sym)
                    break

                # Attach price/ATR from the matching signal
                sig = next((s for s in signals if s.symbol == sym), None)
                entry = sig.entry_price if sig else 0.0
                atr   = sig.atr        if sig else 0.0

                decisions.append(AllocationDecision(
                    symbol=sym, direction=direc,
                    usdt_allocation=alloc, leverage=lev,
                    reasoning=reason,
                    entry_price=entry, atr=atr,
                    confidence=sig.confidence if sig else 0.5,
                ))
                total_alloc += alloc

            logger.info(
                "PortfolioAllocator: equity=%.2f avail=%.2f → %d positions, "
                "total allocated=%.2f USDT",
                equity, available_balance, len(decisions), total_alloc,
            )
            for d in decisions:
                logger.info(
                    "  → %s %s  alloc=$%.2f  lev=%dx | %s",
                    d.symbol, "LONG" if d.direction == 1 else "SHORT",
                    d.usdt_allocation, d.leverage, d.reasoning,
                )
            return decisions

        except Exception as exc:
            logger.warning("PortfolioAllocator Claude call failed (%s) — fallback", exc)
            return self._simple_fallback(available_balance, signals)

    # ──────────────────────────────────────────────────────────────────────────

    def _simple_fallback(
        self, available_balance: float, signals: list
    ) -> List[AllocationDecision]:
        """
        No API: take the top-1 signal and allocate 80% of available balance.
        """
        if not signals:
            return []
        s   = signals[0]
        lev = 10 if available_balance < 50 else (7 if available_balance < 200 else 5)
        alloc = round(available_balance * 0.80, 2)
        return [AllocationDecision(
            symbol=s.symbol, direction=s.direction,
            usdt_allocation=alloc, leverage=lev,
            reasoning=f"Fallback: top signal {s.side} conf={s.confidence:.2f}",
            entry_price=s.entry_price, atr=s.atr,
            confidence=s.confidence,
        )]
