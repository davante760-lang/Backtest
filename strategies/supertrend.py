"""
Strategy 3: Supertrend.
10-period ATR with 3x multiplier. Enter on direction flip.
ATR trailing stop at 2x.
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_supertrend(high, low, close, atr_period, multiplier):
    """
    Calculate Supertrend indicator.
    Returns a direction array: 1 = uptrend (bullish), -1 = downtrend (bearish).
    """
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)

    # ATR
    prev_c = c.shift(1)
    tr = pd.concat([
        h - l,
        (h - prev_c).abs(),
        (l - prev_c).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(int(atr_period)).mean()

    # HL2 midpoint
    hl2 = (h + l) / 2

    # Basic upper and lower bands
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    # Final bands with trend-following logic
    n = len(c)
    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    direction = np.zeros(n)

    for i in range(1, n):
        if np.isnan(basic_upper.iloc[i]):
            final_upper[i] = np.nan
            final_lower[i] = np.nan
            direction[i] = 0
            continue

        # Upper band: take the lesser of current basic_upper and previous
        # final_upper if previous close was above previous final_upper
        if np.isnan(final_upper[i - 1]):
            final_upper[i] = basic_upper.iloc[i]
        else:
            if basic_upper.iloc[i] < final_upper[i - 1] or c.iloc[i - 1] > final_upper[i - 1]:
                final_upper[i] = basic_upper.iloc[i]
            else:
                final_upper[i] = final_upper[i - 1]

        # Lower band: take the greater of current basic_lower and previous
        # final_lower if previous close was below previous final_lower
        if np.isnan(final_lower[i - 1]):
            final_lower[i] = basic_lower.iloc[i]
        else:
            if basic_lower.iloc[i] > final_lower[i - 1] or c.iloc[i - 1] < final_lower[i - 1]:
                final_lower[i] = basic_lower.iloc[i]
            else:
                final_lower[i] = final_lower[i - 1]

        # Direction: 1 = bullish (price above lower band), -1 = bearish
        if direction[i - 1] == 0:
            # Initial direction based on close vs bands
            direction[i] = 1 if c.iloc[i] > final_upper[i] else -1
        elif direction[i - 1] == 1:
            # Was bullish; flip to bearish if close drops below final lower band
            direction[i] = -1 if c.iloc[i] < final_lower[i] else 1
        else:
            # Was bearish; flip to bullish if close rises above final upper band
            direction[i] = 1 if c.iloc[i] > final_upper[i] else -1

    return direction


class Supertrend(ForexStrategyBase):
    """Supertrend strategy: enter on direction flip, trail with ATR."""

    strategy_id = 3
    strategy_name = "Supertrend"
    family = "trend_following"

    # Optimizable parameters
    st_atr_period = 10
    multiplier = 3.0
    atr_sl_mult = 2.0
    atr_tp_mult = 3.0
    exit_variant = "trailing_stop"
    atr_trail_mult = 2.0
    session_filter = False

    def init(self):
        super().init()
        self.st_direction = self.I(
            _calc_supertrend,
            self.data.High, self.data.Low, self.data.Close,
            self.st_atr_period, self.multiplier,
            overlay=False,
        )

    def generate_signal(self) -> int:
        if len(self.data) < 2:
            return 0

        curr_dir = self.st_direction[-1]
        prev_dir = self.st_direction[-2]

        # No valid direction yet
        if curr_dir == 0 or prev_dir == 0:
            return 0

        # Direction flip from bearish to bullish
        if prev_dir == -1 and curr_dir == 1:
            return 1

        # Direction flip from bullish to bearish
        if prev_dir == 1 and curr_dir == -1:
            return -1

        return 0
