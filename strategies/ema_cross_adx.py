"""
Strategies 1 & 2: EMA Crossover + ADX Filter.
  - Strategy 1 (EMA 9/21 + ADX): fast=9, slow=21, ADX>20
  - Strategy 2 (EMA 20/50 + ADX): fast=20, slow=50, ADX>20
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_ema(close, period):
    """Calculate EMA using pandas ewm. Returns numpy array."""
    return pd.Series(close).ewm(span=int(period), adjust=False).mean().values


def _calc_adx(high, low, close, period):
    """Calculate ADX from raw OHLC arrays. Returns numpy array."""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)

    plus_dm = h.diff()
    minus_dm = -l.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs(),
    ], axis=1).max(axis=1)

    p = int(period)
    atr = tr.ewm(alpha=1 / p, min_periods=p).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / p, min_periods=p).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / p, min_periods=p).mean() / atr)

    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di))
    adx = dx.ewm(alpha=1 / p, min_periods=p).mean()

    return adx.values


# ---------------------------------------------------------------------------
# Strategy 1: EMA 9/21 + ADX
# ---------------------------------------------------------------------------
class EMACrossADX_9_21(ForexStrategyBase):
    """EMA 9/21 crossover filtered by ADX > threshold."""

    strategy_id = 1
    strategy_name = "EMA Cross 9/21 + ADX"
    family = "trend_following"

    # Optimizable parameters
    fast_ema = 9
    slow_ema = 21
    adx_threshold = 20
    adx_period = 14
    atr_sl_mult = 1.5
    atr_tp_mult = 2.5
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        self.fast = self.I(
            _calc_ema, self.data.Close, self.fast_ema, overlay=True
        )
        self.slow = self.I(
            _calc_ema, self.data.Close, self.slow_ema, overlay=True
        )
        self.adx = self.I(
            _calc_adx, self.data.High, self.data.Low,
            self.data.Close, self.adx_period, overlay=False
        )

    def generate_signal(self) -> int:
        # Need at least 2 bars to detect a cross
        if len(self.data) < 2:
            return 0

        # Check ADX filter
        if np.isnan(self.adx[-1]) or self.adx[-1] < self.adx_threshold:
            return 0

        # Detect crossover on this bar
        fast_now = self.fast[-1]
        fast_prev = self.fast[-2]
        slow_now = self.slow[-1]
        slow_prev = self.slow[-2]

        if np.isnan(fast_prev) or np.isnan(slow_prev):
            return 0

        # Bullish cross: fast crosses above slow
        if fast_prev <= slow_prev and fast_now > slow_now:
            return 1

        # Bearish cross: fast crosses below slow
        if fast_prev >= slow_prev and fast_now < slow_now:
            return -1

        return 0


# ---------------------------------------------------------------------------
# Strategy 2: EMA 20/50 + ADX
# ---------------------------------------------------------------------------
class EMACrossADX_20_50(ForexStrategyBase):
    """EMA 20/50 crossover filtered by ADX > threshold."""

    strategy_id = 2
    strategy_name = "EMA Cross 20/50 + ADX"
    family = "trend_following"

    # Optimizable parameters
    fast_ema = 20
    slow_ema = 50
    adx_threshold = 20
    adx_period = 14
    atr_sl_mult = 2.0
    atr_tp_mult = 3.0
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        self.fast = self.I(
            _calc_ema, self.data.Close, self.fast_ema, overlay=True
        )
        self.slow = self.I(
            _calc_ema, self.data.Close, self.slow_ema, overlay=True
        )
        self.adx = self.I(
            _calc_adx, self.data.High, self.data.Low,
            self.data.Close, self.adx_period, overlay=False
        )

    def generate_signal(self) -> int:
        if len(self.data) < 2:
            return 0

        if np.isnan(self.adx[-1]) or self.adx[-1] < self.adx_threshold:
            return 0

        fast_now = self.fast[-1]
        fast_prev = self.fast[-2]
        slow_now = self.slow[-1]
        slow_prev = self.slow[-2]

        if np.isnan(fast_prev) or np.isnan(slow_prev):
            return 0

        if fast_prev <= slow_prev and fast_now > slow_now:
            return 1

        if fast_prev >= slow_prev and fast_now < slow_now:
            return -1

        return 0
