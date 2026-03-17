#!/usr/bin/env python3
"""
scripts/train_model.py
-----------------------
Train (or retrain) the LSTM model for one or more symbols and save
the weights to models/saved/.

Usage
-----
    python scripts/train_model.py                    # train all symbols in config
    python scripts/train_model.py --symbols BTCUSDT  # single symbol
    python scripts/train_model.py --symbols BTCUSDT ETHUSDT
"""

import argparse
import logging
import sys
import os

# ── Make sure the project root is on sys.path ────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import SYMBOLS, SEQUENCE_LENGTH, EPOCHS, BATCH_SIZE
from data.fetcher import DataFetcher
from data.processor import DataProcessor
from features.feature_engineer import FeatureEngineer
from models.lstm_model import LSTMModel
from monitoring.logger import setup_logging

logger = logging.getLogger(__name__)


def train_symbol(symbol: str, fetcher: DataFetcher) -> None:
    logger.info("=" * 60)
    logger.info("Training model for %s", symbol)
    logger.info("=" * 60)

    # ── Fetch data ────────────────────────────────────────────────────────────
    logger.info("Fetching klines for %s …", symbol)
    df_raw = fetcher.get_klines(symbol, limit=1000)
    logger.info("  → %d candles fetched", len(df_raw))

    # ── Feature engineering ───────────────────────────────────────────────────
    fe     = FeatureEngineer()
    df_feat = fe.build(df_raw)
    logger.info("  → %d feature rows, %d columns", len(df_feat), len(df_feat.columns))

    if len(df_feat) < SEQUENCE_LENGTH + 50:
        logger.error("Not enough data to train (%d rows). Skipping.", len(df_feat))
        return

    # ── Scale + create sequences ──────────────────────────────────────────────
    proc   = DataProcessor()
    scaled = proc.fit_transform(df_feat)
    X, y   = proc.create_sequences(scaled, SEQUENCE_LENGTH)
    X_tr, X_te, y_tr, y_te = proc.train_test_split(X, y, test_ratio=0.15)
    logger.info("  → Training samples: %d, Test samples: %d", len(X_tr), len(X_te))

    # ── Build and train ───────────────────────────────────────────────────────
    input_size = X.shape[2]
    model = LSTMModel(input_size=input_size)
    model.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=BATCH_SIZE)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    metrics = model.evaluate(X_te, y_te)
    logger.info("Test metrics for %s: %s", symbol, metrics)

    # ── Save ──────────────────────────────────────────────────────────────────
    path = model.save(symbol)
    logger.info("Model saved → %s", path)


def main():
    setup_logging("INFO")

    parser = argparse.ArgumentParser(
        description="Train LSTM models for Binance Futures symbols.")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS,
                        help="List of symbols to train (default: all in config).")
    args = parser.parse_args()

    fetcher = DataFetcher()

    for symbol in args.symbols:
        try:
            train_symbol(symbol, fetcher)
        except Exception as exc:
            logger.error("Failed to train %s: %s", symbol, exc, exc_info=True)

    logger.info("Training complete for: %s", args.symbols)


if __name__ == "__main__":
    main()
