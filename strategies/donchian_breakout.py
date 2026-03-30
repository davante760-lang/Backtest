"""
Strategy 5: Donchian Channel Breakout with ADX Filter.

Long when close breaks above the upper Donchian channel (highest high over N bars).
Short when close breaks below the lower Donchian channel (lowest low over N bars).
ADX must be above threshold to confirm a trending environment.
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_adx(high, low, close, period):
    """
    Calculate Average Directional Index (ADX).

    Args:
        high: numpy array of high prices
        low: numpy array of low prices
        close: numpy array of close prices
        period: lookback period for smoothing

    Returns:
        numpy array of ADX values
    """
    n = len(high)
    adx = np.full(n, np.nan)

    if n < period * 2:
        return adx

    h = pd.Series(high, dtype=float)
    l = pd.Series(low, dtype=float)
    c = pd.Series(close, dtype=float)

    # Directional movement
    up_move = h.diff()
    down_move = -l.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # True Range
    prev_c = c.shift(1)
    tr = pd.concat([
        h - l,
        (h - prev_c).abs(),
        (l - prev_c).abs(),
    ], axis=1).max(axis=1).values

    # Wilder smoothing (exponential with alpha = 1/period)
    alpha = 1.0 / period

    smooth_tr = np.full(n, np.nan)
    smooth_plus = np.full(n, np.nan)
    smooth_minus = np.full(n, np.nan)

    # Seed with simple sum of the first `period` values
    smooth_tr[period] = np.nansum(tr[1:period + 1])
    smooth_plus[period] = np.nansum(plus_dm[1:period + 1])
    smooth_minus[period] = np.nansum(minus_dm[1:period + 1])

    for i in range(period + 1, n):
        smooth_tr[i] = smooth_tr[i - 1] - (smooth_tr[i - 1] / period) + tr[i]
        smooth_plus[i] = smooth_plus[i - 1] - (smooth_plus[i - 1] / period) + plus_dm[i]
        smooth_minus[i] = smooth_minus[i - 1] - (smooth_minus[i - 1] / period) + minus_dm[i]

    # +DI / -DI
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * smooth_plus / smooth_tr
        minus_di = 100.0 * smooth_minus / smooth_tr
        dx = 100.0 * np.abs(plus_di - minus_di) / (plus_di + minus_di)

    # ADX = Wilder-smoothed DX
    dx = np.where(np.isfinite(dx), dx, np.nan)

    first_valid = period * 2
    if first_valid < n:
        adx[first_valid] = np.nanmean(dx[period:first_valid + 1])
        for i in range(first_valid + 1, n):
            if np.isnan(adx[i - 1]) or np.isnan(dx[i]):
                adx[i] = adx[i - 1] if not np.isnan(adx[i - 1]) else np.nan
            else:
                adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    return adx


def _calc_donchian_upper(high, period):
    """Highest high over the previous N bars (shifted to avoid lookahead)."""
    s = pd.Series(high, dtype=float)
    return s.shift(1).rolling(int(period)).max().values


def _calc_donchian_lower(low, period):
    """Lowest low over the previous N bars (shifted to avoid lookahead)."""
    s = pd.Series(low, dtype=float)
    return s.shift(1).rolling(int(period)).min().values


class DonchianBreakout(ForexStrategyBase):
    """
    Strategy 5 -- Donchian Channel breakout with ADX trend filter.

    Enter long when close breaks above the upper channel.
    Enter short when close breaks below the lower channel.
    ADX must exceed `adx_threshold` to confirm trend strength.
    """

    # Strategy metadata
    strategy_id = 5
    strategy_name = "DonchianBreakout"
    family = "breakout"

    # Donchian / ADX parameters
    period = 20
    adx_threshold = 20

    # Exit parameters
    atr_sl_mult = 2.0
    atr_tp_mult = 3.0

    def init(self):
        super().init()

        self.upper = self.I(
            _calc_donchian_upper, self.data.High, self.period,
            overlay=True, name="Donchian_Upper",
        )
        self.lower = self.I(
            _calc_donchian_lower, self.data.Low, self.period,
            overlay=True, name="Donchian_Lower",
        )
        self.adx = self.I(
            _calc_adx, self.data.High, self.data.Low, self.data.Close,
            self.period, overlay=False, name="ADX",
        )

    def generate_signal(self) -> int:
        # Need at least enough data for indicators to be valid
        if len(self.data) < self.period * 2 + 1:
            return 0

        upper = self.upper[-1]
        lower = self.lower[-1]
        adx_val = self.adx[-1]
        close = self.data.Close[-1]

        # Require valid indicator values
        if np.isnan(upper) or np.isnan(lower) or np.isnan(adx_val):
            return 0

        # ADX filter: only trade in trending conditions
        if adx_val < self.adx_threshold:
            return 0

        # Breakout signals
        if close > upper:
            return 1  # Long
        if close < lower:
            return -1  # Short

        return 0
