"""
Strategy 10: RSI Divergence.
Detects bullish/bearish divergence between price and RSI, with a
3-bar confirmation window requiring close back across the RSI 50 level.
  - Bullish divergence: price makes lower low, RSI makes higher low
    -> confirmed when close > RSI 50 within 3 bars
  - Bearish divergence: price makes higher high, RSI makes lower high
    -> confirmed when close < RSI 50 within 3 bars
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_rsi(close, period):
    """Calculate RSI using Wilder-style EWM smoothing. Returns numpy array."""
    c = pd.Series(close)
    delta = c.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)
    p = int(period)
    avg_gain = gains.ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.fillna(50.0).values


class RSIDivergence(ForexStrategyBase):
    """RSI divergence with 3-bar confirmation window."""

    strategy_id = 10
    strategy_name = "RSI Divergence"
    family = "momentum"

    # Strategy-specific parameters
    rsi_period = 14
    lookback = 14

    # Exit parameters
    atr_sl_mult = 2.0
    atr_tp_mult = 2.5
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        self.rsi = self.I(
            _calc_rsi, self.data.Close, self.rsi_period, overlay=False
        )
        # Pending signal tracking:
        # _pending_direction:  1 = bullish divergence detected, -1 = bearish
        # _pending_countdown:  bars remaining in the confirmation window
        self._pending_direction = 0
        self._pending_countdown = 0

    def generate_signal(self) -> int:
        n = len(self.data)
        lb = int(self.lookback)
        if n < lb + 1:
            return 0

        # --- Check for confirmation of a pending divergence signal ---
        if self._pending_direction != 0 and self._pending_countdown > 0:
            self._pending_countdown -= 1
            rsi_now = self.rsi[-1]

            if np.isnan(rsi_now):
                # Can't confirm; keep waiting
                if self._pending_countdown <= 0:
                    self._pending_direction = 0
                return 0

            # Bullish confirmation: RSI crosses back above 50
            if self._pending_direction == 1 and rsi_now > 50:
                self._pending_direction = 0
                self._pending_countdown = 0
                return 1

            # Bearish confirmation: RSI crosses back below 50
            if self._pending_direction == -1 and rsi_now < 50:
                self._pending_direction = 0
                self._pending_countdown = 0
                return -1

            # Window expired without confirmation
            if self._pending_countdown <= 0:
                self._pending_direction = 0
            return 0

        # --- Scan for new divergence ---
        rsi_now = self.rsi[-1]
        if np.isnan(rsi_now):
            return 0

        # Price and RSI over the lookback window
        # Current values
        price_now = self.data.Close[-1]
        # Lowest price and corresponding RSI in the lookback
        price_low = price_now
        rsi_at_price_low = rsi_now
        price_high = price_now
        rsi_at_price_high = rsi_now

        for i in range(2, lb + 1):
            p = self.data.Close[-i]
            r = self.rsi[-i]
            if np.isnan(r):
                continue
            if p < price_low:
                price_low = p
                rsi_at_price_low = r
            if p > price_high:
                price_high = p
                rsi_at_price_high = r

        # Bullish divergence: price makes a lower low, RSI makes a higher low
        if price_now < price_low or np.isclose(price_now, price_low):
            # Price at or near its lowest in the lookback
            # Compare current RSI to the RSI at the previous price low
            pass  # handled below

        # More precise: find the lowest price bar and the current bar
        # and check the RSI relationship
        # Bullish: price_now <= price_low (new low) but rsi_now > rsi_at_price_low
        if price_now <= price_low and rsi_now > rsi_at_price_low:
            # Need price_now to actually be at a low relative to lookback
            # Check that the previous low wasn't the current bar itself
            if not np.isclose(rsi_now, rsi_at_price_low):
                self._pending_direction = 1
                self._pending_countdown = 3
                return 0

        # Bearish: price_now >= price_high (new high) but rsi_now < rsi_at_price_high
        if price_now >= price_high and rsi_now < rsi_at_price_high:
            if not np.isclose(rsi_now, rsi_at_price_high):
                self._pending_direction = -1
                self._pending_countdown = 3
                return 0

        return 0
