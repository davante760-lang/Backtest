"""
Strategy 9: MACD Momentum.
Enter on MACD/signal line crossover when MACD is on the correct side of zero.
  - Long:  MACD crosses above signal AND MACD > 0
  - Short: MACD crosses below signal AND MACD < 0
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_ema(close, period):
    """Calculate EMA using pandas ewm. Returns numpy array."""
    return pd.Series(close).ewm(span=int(period), adjust=False).mean().values


def _calc_macd(close, fast, slow, signal_period):
    """
    Calculate MACD line, signal line, and histogram.
    Returns a 2D array: column 0 = MACD, column 1 = signal.
    """
    c = pd.Series(close)
    fast_ema = c.ewm(span=int(fast), adjust=False).mean()
    slow_ema = c.ewm(span=int(slow), adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=int(signal_period), adjust=False).mean()
    # Stack as columns so self.I() returns a 2-row array
    return np.column_stack([macd_line.values, signal_line.values]).T


class MACDMomentum(ForexStrategyBase):
    """MACD crossover with zero-line filter."""

    strategy_id = 9
    strategy_name = "MACD Momentum"
    family = "momentum"

    # Strategy-specific parameters
    fast = 12
    slow = 26
    signal_period = 9

    # Exit parameters
    atr_sl_mult = 1.5
    atr_tp_mult = 3.0
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        # self.macd_data[0] = MACD line, self.macd_data[1] = signal line
        self.macd_data = self.I(
            _calc_macd, self.data.Close,
            self.fast, self.slow, self.signal_period,
            overlay=False,
        )

    def generate_signal(self) -> int:
        if len(self.data) < 2:
            return 0

        # Current and previous MACD / signal values
        macd_now = self.macd_data[0, -1]
        macd_prev = self.macd_data[0, -2]
        sig_now = self.macd_data[1, -1]
        sig_prev = self.macd_data[1, -2]

        if np.isnan(macd_prev) or np.isnan(sig_prev):
            return 0

        # Bullish: MACD crosses above signal AND MACD is above zero
        if macd_prev <= sig_prev and macd_now > sig_now:
            if macd_now > 0:
                return 1

        # Bearish: MACD crosses below signal AND MACD is below zero
        if macd_prev >= sig_prev and macd_now < sig_now:
            if macd_now < 0:
                return -1

        return 0
