#!/usr/bin/env python3
"""
scripts/backtest.py
--------------------
Run a backtest using Claude as the signal engine.

To keep API costs low, Claude is called every --sample-every candles
(default 24 → roughly daily on a 1h chart). A cheaper model
(claude-haiku-4-5) is used by default; override with --model.

Cost estimate:
  500 candles / 24 = ~21 calls × claude-haiku-4-5 ≈ < $0.01 per symbol

Usage
-----
    python scripts/backtest.py
    python scripts/backtest.py --symbol ETHUSDT --equity 5000
    python scripts/backtest.py --symbol BTCUSDT --sample-every 12 --model claude-opus-4-6
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetcher import DataFetcher
from features.feature_engineer import FeatureEngineer
from models.claude_trader import ClaudeTrader
from backtesting.claude_engine import ClaudeBacktestEngine
from backtesting.metrics import BacktestMetrics
from monitoring.logger import setup_logging

logger = logging.getLogger(__name__)


def run_backtest(
    symbol: str,
    initial_equity: float,
    sample_every: int,
    model: str,
    fetcher: DataFetcher,
) -> None:
    logger.info("=" * 60)
    logger.info("Claude Backtest — %s", symbol)
    logger.info("  Model       : %s", model)
    logger.info("  Sample every: %d candles", sample_every)
    logger.info("  Equity      : %.2f USDT", initial_equity)
    logger.info("=" * 60)

    # ── Fetch + engineer features ──────────────────────────────────────────────
    df_raw  = fetcher.get_klines(symbol, limit=1000)
    fe      = FeatureEngineer()
    df_feat = fe.build(df_raw)
    logger.info("Feature rows: %d, columns: %d", len(df_feat), len(df_feat.columns))

    if len(df_feat) < sample_every * 3:
        logger.error(
            "Not enough data for backtest (%d rows, need at least %d).",
            len(df_feat), sample_every * 3,
        )
        return

    # ── ClaudeTrader (use a cost-effective model for backtesting) ──────────────
    trader = ClaudeTrader(model=model)

    # ── Run ────────────────────────────────────────────────────────────────────
    engine = ClaudeBacktestEngine(
        claude_trader=trader,
        df=df_feat,
        symbol=symbol,
        initial_equity=initial_equity,
        sample_every=sample_every,
    )
    result = engine.run()

    # ── Report ─────────────────────────────────────────────────────────────────
    BacktestMetrics(result).print_report()


def main():
    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Backtest with Claude AI signals.")
    parser.add_argument("--symbol",       default="BTCUSDT")
    parser.add_argument("--equity",       type=float, default=10_000.0)
    parser.add_argument("--sample-every", type=int,   default=24,
                        help="Call Claude every N candles (default 24).")
    parser.add_argument("--model",        default="claude-haiku-4-5",
                        help="Claude model ID (default: claude-haiku-4-5 for cost).")
    args = parser.parse_args()

    fetcher = DataFetcher()
    try:
        run_backtest(
            symbol=args.symbol,
            initial_equity=args.equity,
            sample_every=args.sample_every,
            model=args.model,
            fetcher=fetcher,
        )
    except Exception as exc:
        logger.error("Backtest failed: %s", exc, exc_info=True)


if __name__ == "__main__":
    main()
