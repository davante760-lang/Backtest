"""
Strategy 8: Stochastic Crossover in Ranging Regimes.
Trades stochastic %K/%D crossovers only when ADX < 25 (ranging market).
Long: %K crosses above %D from oversold (<20).
Short: %K crosses below %D from overbought (>80).
ATR stop 1.5x, target mid-range. Time stop: 10 bars.
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_stoch_k(high, low, close, k_period):
    """Calculate Stochastic %K. Returns numpy array."""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)

    p = int(k_period)
    lowest_low = l.rolling(p).min()
    highest_high = h.rolling(p).max()

    denom = highest_high - lowest_low
    # Avoid division by zero
    denom = denom.replace(0.0, np.nan)
    k = ((c - lowest_low) / denom) * 100.0
    return k.values


def _calc_stoch_d(high, low, close, k_period, d_period):
    """Calculate Stochastic %D (SMA of %K). Returns numpy array."""
    k = pd.Series(_calc_stoch_k(high, low, close, k_period))
    d = k.rolling(int(d_period)).mean()
    return d.values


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


def _calc_range_mid(high, low, k_period):
    """Calculate midpoint of the recent range. Returns numpy array."""
    h = pd.Series(high)
    l = pd.Series(low)
    p = int(k_period)
    lowest_low = l.rolling(p).min()
    highest_high = h.rolling(p).max()
    return ((highest_high + lowest_low) / 2.0).values


class StochasticRange(ForexStrategyBase):
    """Stochastic crossover strategy filtered for ranging regimes (ADX < ceiling)."""

    strategy_id = 8
    strategy_name = "Stochastic Range"
    family = "mean_reversion"

    # Optimizable parameters
    k_period = 14
    d_period = 3
    adx_period = 14
    adx_ceiling = 25
    stoch_oversold = 20
    stoch_overbought = 80
    atr_sl_mult = 1.5
    atr_tp_mult = 2.0  # fallback; mid-range TP used via next() override
    time_stop_bars = 10
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        self.stoch_k = self.I(
            _calc_stoch_k, self.data.High, self.data.Low,
            self.data.Close, self.k_period, overlay=False,
        )
        self.stoch_d = self.I(
            _calc_stoch_d, self.data.High, self.data.Low,
            self.data.Close, self.k_period, self.d_period, overlay=False,
        )
        self.adx = self.I(
            _calc_adx, self.data.High, self.data.Low,
            self.data.Close, self.adx_period, overlay=False,
        )
        self.range_mid = self.I(
            _calc_range_mid, self.data.High, self.data.Low,
            self.k_period, overlay=True,
        )

    def generate_signal(self) -> int:
        if len(self.data) < 2:
            return 0

        k_now = self.stoch_k[-1]
        k_prev = self.stoch_k[-2]
        d_now = self.stoch_d[-1]
        d_prev = self.stoch_d[-2]
        adx_val = self.adx[-1]

        if any(np.isnan(v) for v in [k_now, k_prev, d_now, d_prev, adx_val]):
            return 0

        # Only trade in ranging regimes
        if adx_val >= self.adx_ceiling:
            return 0

        # Long: %K crosses above %D from oversold zone
        if k_prev <= d_prev and k_now > d_now and k_prev < self.stoch_oversold:
            return 1

        # Short: %K crosses below %D from overbought zone
        if k_prev >= d_prev and k_now < d_now and k_prev > self.stoch_overbought:
            return -1

        return 0

    def next(self):
        """Override next() to set TP to mid-range instead of fixed ATR TP."""
        # Manage existing position
        if self.position:
            self._bars_in_trade += 1
            self._manage_position()
            return

        # Generate new signal
        signal = self.generate_signal()
        if signal == 0:
            return

        # Session filter
        if self.session_filter and not self._is_active_session():
            return

        # Get current ATR for stop sizing
        current_atr = self.atr[-1]
        if np.isnan(current_atr) or current_atr <= 0:
            return

        mid_range = self.range_mid[-1]
        if np.isnan(mid_range):
            return

        sl_distance = self.atr_sl_mult * current_atr
        close = self.data.Close[-1]

        if signal == 1:  # Long
            sl_price = close - sl_distance
            tp_price = mid_range
            # Only enter if mid-range is above entry
            if tp_price <= close:
                return
            self.buy(sl=sl_price, tp=tp_price)

        elif signal == -1:  # Short
            sl_price = close + sl_distance
            tp_price = mid_range
            # Only enter if mid-range is below entry
            if tp_price >= close:
                return
            self.sell(sl=sl_price, tp=tp_price)

        self._bars_in_trade = 0
        self._entry_bar = len(self.data) - 1
