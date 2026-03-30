"""
Strategy 6: Bollinger Squeeze Breakout.

Enter when Bollinger Band bandwidth contracts below its 20-period SMA
(the "squeeze"), then a candle closes outside the band.
Direction is determined by the breakout side.
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_bb_upper(close, period, num_std):
    """Upper Bollinger Band: SMA + num_std * rolling std."""
    s = pd.Series(close, dtype=float)
    sma = s.rolling(int(period)).mean()
    std = s.rolling(int(period)).std()
    return (sma + num_std * std).values


def _calc_bb_lower(close, period, num_std):
    """Lower Bollinger Band: SMA - num_std * rolling std."""
    s = pd.Series(close, dtype=float)
    sma = s.rolling(int(period)).mean()
    std = s.rolling(int(period)).std()
    return (sma - num_std * std).values


def _calc_bb_middle(close, period):
    """Middle Bollinger Band (SMA)."""
    s = pd.Series(close, dtype=float)
    return s.rolling(int(period)).mean().values


def _calc_bb_bandwidth(close, period, num_std):
    """
    Bollinger Band bandwidth: (upper - lower) / middle.

    Measures volatility relative to the moving average.
    """
    s = pd.Series(close, dtype=float)
    sma = s.rolling(int(period)).mean()
    std = s.rolling(int(period)).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    with np.errstate(divide="ignore", invalid="ignore"):
        bw = ((upper - lower) / sma).values
    bw = np.where(np.isfinite(bw), bw, np.nan)
    return bw


def _calc_bandwidth_sma(close, period, num_std, sma_period):
    """
    SMA of Bollinger Band bandwidth.

    Used to detect squeeze: bandwidth < its own SMA means contraction.
    """
    bw = _calc_bb_bandwidth(close, period, num_std)
    bw_series = pd.Series(bw)
    return bw_series.rolling(int(sma_period)).mean().values


class BollingerSqueeze(ForexStrategyBase):
    """
    Strategy 6 -- Bollinger Squeeze breakout.

    The "squeeze" is detected when BB bandwidth drops below its
    own 20-period SMA, signalling low volatility. A trade is
    entered when a candle closes outside the Bollinger Band
    during or just after a squeeze, anticipating a volatility
    expansion move.
    """

    # Strategy metadata
    strategy_id = 6
    strategy_name = "BollingerSqueeze"
    family = "breakout"

    # Bollinger Band parameters
    bb_period = 20
    bb_std = 2.0

    # Exit parameters
    atr_sl_mult = 1.5
    atr_tp_mult = 2.5
    time_stop_bars = 15

    def init(self):
        super().init()

        self.bb_upper = self.I(
            _calc_bb_upper, self.data.Close, self.bb_period, self.bb_std,
            overlay=True, name="BB_Upper",
        )
        self.bb_lower = self.I(
            _calc_bb_lower, self.data.Close, self.bb_period, self.bb_std,
            overlay=True, name="BB_Lower",
        )
        self.bb_middle = self.I(
            _calc_bb_middle, self.data.Close, self.bb_period,
            overlay=True, name="BB_Middle",
        )
        self.bandwidth = self.I(
            _calc_bb_bandwidth, self.data.Close, self.bb_period, self.bb_std,
            overlay=False, name="BB_Bandwidth",
        )
        self.bandwidth_sma = self.I(
            _calc_bandwidth_sma, self.data.Close, self.bb_period, self.bb_std,
            self.bb_period,  # SMA period for bandwidth = same as bb_period
            overlay=False, name="BW_SMA",
        )

    def generate_signal(self) -> int:
        if len(self.data) < self.bb_period + 1:
            return 0

        close = self.data.Close[-1]
        upper = self.bb_upper[-1]
        lower = self.bb_lower[-1]
        bw = self.bandwidth[-1]
        bw_sma = self.bandwidth_sma[-1]

        # Need valid indicator values
        if any(np.isnan(v) for v in [upper, lower, bw, bw_sma]):
            return 0

        # Squeeze condition: bandwidth is below its SMA (volatility contraction)
        in_squeeze = bw < bw_sma

        if not in_squeeze:
            return 0

        # Breakout from squeeze
        if close > upper:
            return 1  # Long breakout
        if close < lower:
            return -1  # Short breakout

        return 0
