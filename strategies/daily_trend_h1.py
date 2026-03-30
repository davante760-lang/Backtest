"""
Strategy 11: Daily Trend + H1 Entry.
Uses D1 50-EMA direction (from pre-merged data) to set directional bias,
then enters on H1 pullbacks filtered by RSI.
  - D1 uptrend  + H1 RSI < 40 -> long  (pullback in uptrend)
  - D1 downtrend + H1 RSI > 60 -> short (pullback in downtrend)

D1 data is merged to H1 bars by the walk-forward engine before backtesting
runs. The merged columns include 'd1_trend_regime' (trending/ranging/
transitional) and 'd1_ema_above' (True when D1 close > D1 EMA-50).
Anti-lookahead: all D1 features are accessed via self._get_d1_feature()
which returns only the last CLOSED D1 bar's value.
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


class DailyTrendH1(ForexStrategyBase):
    """D1 trend bias with H1 RSI pullback entry."""

    strategy_id = 11
    strategy_name = "Daily Trend + H1 Entry"
    family = "multi_timeframe"

    # Strategy-specific parameters
    d1_ema_period = 50   # used at data-prep time; kept here for optimizer grid
    h1_rsi_period = 14

    # Exit parameters (H1 ATR)
    atr_sl_mult = 1.5
    atr_tp_mult = 2.5
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        self.h1_rsi = self.I(
            _calc_rsi, self.data.Close, self.h1_rsi_period, overlay=False
        )

    def _get_d1_bias(self) -> int:
        """
        Determine directional bias from D1 data.
        Returns 1 (bullish), -1 (bearish), or 0 (no bias / ranging).
        """
        trend_regime = self._get_d1_feature("trend_regime")
        if trend_regime is None:
            return 0

        # Only trade when D1 is trending (not ranging or transitional)
        if trend_regime != "trending":
            return 0

        # Check EMA direction via pre-merged column
        ema_above = self._get_d1_feature("ema_above")
        if ema_above is not None:
            # d1_ema_above is True when D1 close > D1 EMA
            if ema_above:
                return 1   # uptrend
            else:
                return -1  # downtrend

        # Fallback: use ADX directional indicators if available
        # d1_adx is always present from the regime detector
        adx_val = self._get_d1_feature("adx")
        if adx_val is not None and not np.isnan(adx_val):
            # Without explicit direction info, cannot determine bias
            return 0

        return 0

    def generate_signal(self) -> int:
        if len(self.data) < 2:
            return 0

        rsi_now = self.h1_rsi[-1]
        if np.isnan(rsi_now):
            return 0

        bias = self._get_d1_bias()
        if bias == 0:
            return 0

        # Long: D1 uptrend and H1 RSI indicates pullback (oversold zone)
        if bias == 1 and rsi_now < 40:
            return 1

        # Short: D1 downtrend and H1 RSI indicates pullback (overbought zone)
        if bias == -1 and rsi_now > 60:
            return -1

        return 0
