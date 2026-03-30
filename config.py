"""
Central configuration for the Forex Strategy Tournament.
All parameters, pairs, thresholds, API keys, and constants.
"""
import os
import hashlib
import json
from datetime import datetime
from pathlib import Path

# Load .env file if present (keeps secrets out of code)
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

# ── Development flag ─────────────────────────────────────────────
# When True, synthetic data is allowed for engineering/testing.
# Hard-disabled for any ranking, export, or deployment artifact.
DEV_ONLY = False

# ── OANDA API ────────────────────────────────────────────────────
OANDA_API_KEY = os.environ.get("OANDA_API_KEY", "")
OANDA_ACCOUNT_ID = os.environ.get("OANDA_ACCOUNT_ID", "")
OANDA_BASE_URL = "https://api-fxtrade.oanda.com"  # live account
OANDA_API_VERSION = "v3"

# ── Account assumptions ──────────────────────────────────────────
ACCOUNT_CURRENCY = "USD"
INITIAL_EQUITY = 10_000.0

# ── Pairs ────────────────────────────────────────────────────────
MAJORS = [
    "EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF",
    "AUD_USD", "USD_CAD", "NZD_USD",
]

MINORS = [
    "EUR_GBP", "EUR_AUD", "EUR_CAD", "EUR_NZD",
    "GBP_JPY", "GBP_AUD", "GBP_CAD",
    "AUD_NZD", "AUD_JPY", "CAD_JPY", "NZD_JPY",
]

ALL_PAIRS = MAJORS + MINORS

# Pairs classified as "exotic crosses" for wider spread fallback
EXOTIC_CROSSES = ["AUD_NZD", "CAD_JPY", "NZD_JPY"]

# ── Pip definitions ──────────────────────────────────────────────
JPY_PAIRS = [p for p in ALL_PAIRS if "JPY" in p]

def pip_size(pair: str) -> float:
    return 0.01 if pair in JPY_PAIRS else 0.0001

# Minimum trade size (OANDA micro lot)
MIN_LOT_SIZE = 1_000
LOT_ROUNDING = 1_000  # floor to nearest 1,000 units

# ── Timeframes ───────────────────────────────────────────────────
SIGNAL_TIMEFRAMES = ["H1", "H4"]
REGIME_TIMEFRAME = "D1"
ALL_TIMEFRAMES = ["H1", "H4", "D1"]

# OANDA granularity mapping
OANDA_GRANULARITY = {
    "H1": "H1",
    "H4": "H4",
    "D1": "D",
}

# Expected candle cadence in minutes
TIMEFRAME_MINUTES = {
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

# ── History depth ────────────────────────────────────────────────
MIN_HISTORY_YEARS = 2   # absolute floor
IDEAL_HISTORY_YEARS = 5  # required for final approval

# ── Data cache ───────────────────────────────────────────────────
DATA_CACHE_DIR = "data_cache"
RESULTS_DIR = "results"

# ── Spread fallbacks (pips) ──────────────────────────────────────
# Format: {pair_class: {session: spread_pips}}
SPREAD_FALLBACK = {
    "major": {
        "london_ny": 1.5,
        "asian_offhours": 2.5,
    },
    "minor": {
        "london_ny": 3.0,
        "asian_offhours": 5.0,
    },
    "exotic": {
        "london_ny": 4.0,
        "asian_offhours": 7.0,
    },
}

ROLLOVER_SPREAD_MULTIPLIER = 2.0  # 2x normal spread during rollover window

# ── Slippage (pips) ──────────────────────────────────────────────
SLIPPAGE_BASELINE = 0.5
SLIPPAGE_HIGH_VOL = 1.0
HIGH_VOL_ATR_MULTIPLIER = 2.0  # ATR > 2x 20-period avg = high vol

SLIPPAGE_SENSITIVITY_LEVELS = [0.0, 0.5, 1.0, 2.0]

# Signal decay: entry delayed by N bars
SIGNAL_DECAY_DELAY_BARS = 1
SIGNAL_DECAY_PROFIT_DROP_THRESHOLD = 0.40  # 40% drop = "latency sensitive"

# ── News buffer ──────────────────────────────────────────────────
NEWS_BUFFER_MINUTES = 30  # before and after red-folder events
NEWS_CALENDAR_PATH = "data/news_calendar.csv"

# ── Session definitions (timezone names for DST-aware calc) ──────
SESSION_TIMEZONES = {
    "london": "Europe/London",
    "new_york": "America/New_York",
    "tokyo": "Asia/Tokyo",
    "sydney": "Australia/Sydney",
}

# Rollover window: 5:00 PM ET +/- 15 min
ROLLOVER_ET_HOUR = 17
ROLLOVER_BUFFER_MINUTES = 15

# ── Walk-forward parameters ──────────────────────────────────────
WF_TRAIN_MONTHS = {
    "H1": 12,
    "H4": 24,
    "D1": 24,
}

WF_TEST_MONTHS = {
    "H1": 3,
    "H4": 6,
    "D1": 6,
}

# ── Holdout ──────────────────────────────────────────────────────
HOLDOUT_FRACTION = 0.20  # most recent 20%

# ── Statistical thresholds ───────────────────────────────────────
BOOTSTRAP_ITERATIONS = 1_000
BOOTSTRAP_BLOCK_SIZE = 20
MONTE_CARLO_ITERATIONS = 1_000
DSR_CONFIDENCE_P = 0.05

# ── Stage 1 minimum thresholds ───────────────────────────────────
# High-frequency strategies (H1/H4 indicator-based, strategies 1-11, 14-15)
HF_MIN_TOTAL_TRADES = 100
HF_MIN_FOLD_TRADES = 30
HF_MIN_PROFIT_FACTOR = 1.2
HF_MAX_DRAWDOWN = 0.25

# Low-frequency strategies (D1 carry/momentum, strategies 12-13)
LF_MIN_TRACK_RECORD_MONTHS = 12
LF_MIN_REBALANCE_PERIODS = 24
LF_MIN_PROFIT_FACTOR = 1.1
LF_MAX_DRAWDOWN = 0.20

# Universal thresholds
HOLDOUT_MAX_DRAWDOWN = 0.30
FLASH_CRASH_MAX_SINGLE_TRADE_LOSS = 0.15  # 15% of equity
FLASH_CRASH_GAP_PCT = 0.05  # 5% adverse gap

# ── Ranking ──────────────────────────────────────────────────────
MIN_CALMAR_RATIO = 1.0
TAIL_RATIO_WARNING_THRESHOLD = 0.8
SAMPLE_SIZE_PENALTY_THRESHOLD = 200  # trades below this get 10% Sortino haircut
SAMPLE_SIZE_PENALTY_FACTOR = 0.10
ARCHETYPE_DIVERSITY_CAP = 2  # max per family in final shortlist
MAX_DEPLOYMENT_STRATEGIES = 5

# ── Portfolio rules ──────────────────────────────────────────────
MAX_CONCURRENT_POSITIONS = 5
MAX_CURRENCY_EXPOSURE_PCT = 0.02  # 2% of equity at risk per currency
CORRELATION_THRESHOLD = 0.70
CORRELATION_LOOKBACK_BARS = 60
DAILY_PORTFOLIO_RISK_PCT = 0.025  # 2.5% max daily risk
PER_POSITION_RISK_PCT = 0.005  # 0.5% per position
VOL_ADJUSTMENT_LOOKBACK = 60

# ── Paper trading / live transition ──────────────────────────────
PAPER_TRADING_DURATION = {
    "H1": {"calendar_days": 60, "min_trades": 50},
    "H4": {"calendar_days": 90, "min_trades": 40},
    "D1": {"calendar_days": 120, "min_rebalances": 24},
}

# Reconciliation thresholds
RECON_EXPECTANCY_TOLERANCE = 0.30
RECON_SLIPPAGE_TOLERANCE_PIPS = 0.5
RECON_HIT_RATE_TOLERANCE = 0.10
RECON_TIME_IN_TRADE_TOLERANCE = 0.25
RECON_DD_MULTIPLIER = 1.5
RECON_MISSED_TRADE_THRESHOLD = 0.10

# Kill-switch thresholds
KILL_DD_MULTIPLIER = 1.5
KILL_SINGLE_TRADE_MAX_LOSS = 0.03
KILL_SLIPPAGE_DEVIATION_PIPS = 1.0
KILL_SLIPPAGE_WINDOW = 20
KILL_EXPECTANCY_DROP = 0.50
KILL_SORTINO_FLOOR = 0.5
KILL_CONSECUTIVE_LOSING_MONTHS = 3
KILL_MC_CONFIDENCE_DAYS = 30

# ── Strategy family classification ───────────────────────────────
STRATEGY_FAMILIES = {
    "trend_following": [1, 2, 3, 4],
    "breakout": [5, 6],
    "mean_reversion": [7, 8],
    "momentum": [9, 10],
    "multi_timeframe": [11],
    "carry": [12],
    "cross_sectional": [13],
    "session": [14],
    "volatility": [15],
    "control": [16, 17, 18],
}

STRATEGY_NAMES = {
    1: "EMA Cross 9/21 + ADX",
    2: "EMA Cross 20/50 + ADX",
    3: "Supertrend",
    4: "Double EMA + ATR Trail",
    5: "Donchian Breakout + ADX",
    6: "Bollinger Squeeze Breakout",
    7: "Bollinger + RSI Reversion",
    8: "Stochastic Range",
    9: "MACD Momentum",
    10: "RSI Divergence",
    11: "Daily Trend + H1 Entry",
    12: "Simple Carry",
    13: "Currency Momentum",
    14: "London Breakout",
    15: "ATR Expansion Momentum",
    16: "Random Control",
    17: "Sign-Flipped Control",
    18: "Always-Flat Control",
}

# Strategy ID to family name mapping
def get_family(strategy_id: int) -> str:
    for family, ids in STRATEGY_FAMILIES.items():
        if strategy_id in ids:
            return family
    raise ValueError(f"Unknown strategy ID: {strategy_id}")

# Strategies that use backtesting.py (single-pair bar-based)
BACKTESTING_PY_STRATEGIES = list(range(1, 12)) + [14, 15]

# Strategies that are fully custom (cross-pair)
CUSTOM_STRATEGIES = [12, 13]

# Control strategies (not for live trading)
CONTROL_STRATEGIES = [16, 17, 18]

# ── Parameter grids (pre-registered, capped at 50 per family) ────
PARAMETER_GRIDS = {
    "ema_cross_9_21": {
        "fast_ema": [8, 9, 12],
        "slow_ema": [18, 21, 26],
        "adx_threshold": [18, 20, 25],
    },
    "ema_cross_20_50": {
        "fast_ema": [18, 20, 25],
        "slow_ema": [45, 50, 55],
        "adx_threshold": [18, 20, 25],
    },
    "supertrend": {
        "atr_period": [7, 10, 14],
        "multiplier": [2.5, 3.0, 3.5],
    },
    "ema_trailing": {
        "fast_ema": [8, 9, 12],
        "slow_ema": [18, 21, 26],
        "trail_atr_mult": [1.5, 2.0, 2.5],
    },
    "donchian": {
        "period": [15, 20, 25],
        "adx_threshold": [18, 20, 25],
    },
    "bollinger_squeeze": {
        "bb_period": [18, 20, 25],
        "bb_std": [1.5, 2.0, 2.5],
    },
    "bollinger_rsi": {
        "bb_period": [18, 20, 25],
        "rsi_period": [10, 14, 20],
        "rsi_oversold": [25, 30],
        "rsi_overbought": [70, 75],
    },
    "stochastic": {
        "k_period": [10, 14, 20],
        "d_period": [3, 5],
        "adx_ceiling": [20, 25],
    },
    "macd": {
        "fast": [10, 12, 14],
        "slow": [24, 26, 30],
        "signal": [7, 9, 11],
    },
    "rsi_divergence": {
        "rsi_period": [10, 14, 20],
        "lookback": [10, 14, 20],
    },
    "daily_trend_h1": {
        "d1_ema_period": [40, 50, 60],
        "h1_rsi_period": [10, 14, 20],
    },
    "london_breakout": {
        "atr_sl_mult": [0.8, 1.0, 1.5],
        "range_tp_mult": [1.0, 1.5, 2.0],
    },
    "atr_expansion": {
        "atr_period": [14, 20],
        "expansion_mult": [1.25, 1.5, 2.0],
        "trail_mult": [2.0, 2.5, 3.0],
    },
}

# Max parameter combos per archetype family
MAX_PARAM_COMBOS_PER_FAMILY = 50

# ── Exit variants ────────────────────────────────────────────────
EXIT_VARIANTS = ["fixed_tp", "trailing_stop"]

# ── ATR multipliers (default, overridable per strategy) ──────────
DEFAULT_ATR_SL_MULT = 1.5
DEFAULT_ATR_TP_MULT = 2.5
DEFAULT_ATR_TRAIL_MULT = 2.0
DEFAULT_ATR_PERIOD = 14
DEFAULT_TIME_STOP_BARS = 20

# ── Regime detection ─────────────────────────────────────────────
REGIME_ADX_PERIOD = 14
REGIME_ADX_TRENDING = 25
REGIME_ADX_RANGING = 20
REGIME_ATR_PERIOD = 14
REGIME_ATR_SMA_PERIOD = 60
REGIME_HIGH_VOL_MULT = 1.5
REGIME_LOW_VOL_MULT = 0.7
REGIME_MIN_TRADES_PER_BUCKET = 30

# ── Synthetic data (DEV_ONLY) ────────────────────────────────────
SYNTHETIC_BARS = 20000
SYNTHETIC_START_PRICE = 1.1000
SYNTHETIC_VOLATILITY = 0.001
SYNTHETIC_SPREAD_PIPS = 2.0


def get_pair_class(pair: str) -> str:
    if pair in MAJORS:
        return "major"
    if pair in EXOTIC_CROSSES:
        return "exotic"
    return "minor"


def compute_config_hash() -> str:
    """SHA-256 hash of all pre-registered parameters for experiment tracking."""
    config_data = {
        "parameter_grids": PARAMETER_GRIDS,
        "strategy_families": STRATEGY_FAMILIES,
        "hf_thresholds": {
            "min_trades": HF_MIN_TOTAL_TRADES,
            "min_fold_trades": HF_MIN_FOLD_TRADES,
            "min_pf": HF_MIN_PROFIT_FACTOR,
            "max_dd": HF_MAX_DRAWDOWN,
        },
        "lf_thresholds": {
            "min_months": LF_MIN_TRACK_RECORD_MONTHS,
            "min_rebalances": LF_MIN_REBALANCE_PERIODS,
            "min_pf": LF_MIN_PROFIT_FACTOR,
            "max_dd": LF_MAX_DRAWDOWN,
        },
        "exit_variants": EXIT_VARIANTS,
        "wf_train_months": WF_TRAIN_MONTHS,
        "wf_test_months": WF_TEST_MONTHS,
        "holdout_fraction": HOLDOUT_FRACTION,
    }
    serialized = json.dumps(config_data, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()
