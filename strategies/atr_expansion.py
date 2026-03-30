"""
Strategy 15: ATR Expansion Momentum
Enter when current ATR exceeds its 20-period SMA by 1.5x AND price closes
in the direction of the expansion. ATR stop 2.0x, ATR trailing stop 2.5x.
Time stop: 10 bars.
"""
import pandas as pd
import numpy as np
from strategies.base import ForexStrategyBase
import config


def _calc_atr_sma(high, low, close, atr_period, sma_period):
    """Calculate ATR SMA for expansion detection."""
    h, l, c = pd.Series(high), pd.Series(low), pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(int(atr_period)).mean()
    return atr.rolling(int(sma_period)).mean().values


class ATRExpansionMomentum(ForexStrategyBase):

    strategy_id = 15
    strategy_name = "ATR Expansion Momentum"
    family = "volatility"

    # Parameters
    atr_period = 14
    expansion_sma_period = 20
    expansion_mult = 1.5
    atr_sl_mult = 2.0
    atr_trail_mult = 2.5
    time_stop_bars = 10
    exit_variant = "trailing_stop"

    def init(self):
        super().init()
        self.atr_sma = self.I(
            _calc_atr_sma, self.data.High, self.data.Low, self.data.Close,
            self.atr_period, self.expansion_sma_period, overlay=False
        )

    def generate_signal(self) -> int:
        if len(self.data) < self.expansion_sma_period + self.atr_period + 5:
            return 0

        current_atr = self.atr[-1]
        atr_sma_val = self.atr_sma[-1]

        if np.isnan(current_atr) or np.isnan(atr_sma_val) or atr_sma_val <= 0:
            return 0

        # Check ATR expansion
        if current_atr < self.expansion_mult * atr_sma_val:
            return 0

        # Check price direction of expansion
        close = self.data.Close[-1]
        prev_close = self.data.Close[-2]
        high = self.data.High[-1]
        low = self.data.Low[-1]
        prev_high = self.data.High[-2]
        prev_low = self.data.Low[-2]

        # Higher high = long momentum
        if high > prev_high and close > prev_close:
            return 1

        # Lower low = short momentum
        if low < prev_low and close < prev_close:
            return -1

        return 0
