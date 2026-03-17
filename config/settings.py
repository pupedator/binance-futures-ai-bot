"""
config/settings.py
------------------
All tuneable knobs live here. Secrets loaded from .env.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# API credentials
API_KEY    = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_API_SECRET", "")

# Anthropic / Claude
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_TRADING_MODEL = "claude-opus-4-6"
CLAUDE_BACKTEST_MODEL = "claude-haiku-4-5"

# Set TESTNET=false to switch to real trading
TESTNET = os.getenv("TESTNET", "true").lower() == "true"

# Telegram
TELEGRAM_TOKEN   = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Approved trading pairs — high liquidity only, no micro-caps
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "LINKUSDT", "DOGEUSDT", "FETUSDT",
    "TAOUSDT", "JUPUSDT",
]
BASE_CURRENCY    = "USDT"
TIMEFRAME        = "4h"
LOOKBACK_CANDLES = 300
MIN_VOLUME_USDT  = 50_000_000  # skip anything with < 50M daily volume

# Market scanner (False = only scan SYMBOLS above)
USE_MARKET_SCANNER = False
SCAN_TOP_N       = 10
SCAN_MIN_CHANGE  = 1.0
SCAN_MAX_CHANGE  = 8.0
SCAN_BLACKLIST   = {
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "USDTUSDT",
    "BTCDOMUSDT", "DEFIUSDT", "ALTUSDT",
}

# Risk management
MAX_OPEN_POSITIONS      = 2
RISK_PER_TRADE_PCT      = 0.02     # 2% equity risk per trade
MAX_LEVERAGE            = 5
DEFAULT_LEVERAGE        = 3
STOP_LOSS_ATR_MULT      = 1.5
TAKE_PROFIT_ATR_MULT    = 4.5      # 1:3 R:R
MAX_DRAWDOWN_PCT        = 0.20
DAILY_LOSS_LIMIT_PCT    = 0.08
DAILY_PROFIT_TARGET_PCT = 0.15
TRADE_MAX_HOLD_HOURS    = 48       # close dead trades after 2 days

# Trailing stop + breakeven
TRAILING_SL_ATR_MULT  = 1.5
BREAKEVEN_ATR_TRIGGER = 1.0

# Skip trade if funding rate is extreme (>0.1% per 8h = Binance charges you)
MAX_FUNDING_RATE = 0.001

# Indicator periods
SEQUENCE_LENGTH  = 60   # minimum candles needed before generating signals
RSI_PERIOD       = 14
MACD_FAST        = 12
MACD_SLOW        = 26
MACD_SIGNAL_P    = 9
BB_PERIOD        = 20
BB_STD           = 2
ATR_PERIOD       = 14
EMA_PERIODS      = [9, 21, 50, 200]
VOLUME_MA_PERIOD = 20

# Execution
ORDER_TYPE        = "MARKET"
SLIPPAGE_BPS      = 5          # assumed slippage in bps (backtest only)
LOOP_INTERVAL_SEC = 300        # 5 min between scans

# Paths
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models", "saved")
DATA_CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
LOG_DIR        = os.path.join(BASE_DIR, "logs")
TRADE_LOG_PATH = os.path.join(LOG_DIR, "trades.csv")
PERF_LOG_PATH  = os.path.join(LOG_DIR, "performance.csv")

for _d in (MODEL_SAVE_DIR, DATA_CACHE_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)
