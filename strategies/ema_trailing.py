"""
Strategy 4: Double EMA (9/21) + ATR Trailing Stop.
No fixed TP -- trail at 2x ATR. Time stop exits if not in profit after 20 bars.
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_ema(close, period):
    """Calculate EMA using pandas ewm. Returns numpy array."""
    return pd.Series(close).ewm(span=int(period), adjust=False).mean().values


class EMATrailing(ForexStrategyBase):
    """Double EMA crossover with ATR trailing stop and time stop."""

    strategy_id = 4
    strategy_name = "Double EMA + ATR Trail"
    family = "trend_following"

    # Optimizable parameters
    fast_ema = 9
    slow_ema = 21
    trail_atr_mult = 2.0
    atr_sl_mult = 2.0
    atr_trail_mult = 2.0
    time_stop_bars = 20
    exit_variant = "trailing_stop"
    session_filter = False

    def init(self):
        super().init()
        # Synchronize trail multipliers
        self.atr_trail_mult = self.trail_atr_mult

        self.fast = self.I(
            _calc_ema, self.data.Close, self.fast_ema, overlay=True
        )
        self.slow = self.I(
            _calc_ema, self.data.Close, self.slow_ema, overlay=True
        )

    def generate_signal(self) -> int:
        if len(self.data) < 2:
            return 0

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
