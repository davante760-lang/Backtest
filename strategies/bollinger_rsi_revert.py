"""
Strategy 7: Bollinger Band + RSI Mean Reversion.
Long when price touches lower band AND RSI oversold.
Short when price touches upper band AND RSI overbought.
TP target = Bollinger mid band. ATR stop 1.5x. Time stop: 12 bars.
"""
import numpy as np
import pandas as pd
import config
from strategies.base import ForexStrategyBase


def _calc_sma(close, period):
    """Calculate SMA. Returns numpy array."""
    return pd.Series(close).rolling(int(period)).mean().values


def _calc_bb_upper(close, period, num_std):
    """Calculate Bollinger upper band. Returns numpy array."""
    s = pd.Series(close)
    mid = s.rolling(int(period)).mean()
    std = s.rolling(int(period)).std()
    return (mid + num_std * std).values


def _calc_bb_lower(close, period, num_std):
    """Calculate Bollinger lower band. Returns numpy array."""
    s = pd.Series(close)
    mid = s.rolling(int(period)).mean()
    std = s.rolling(int(period)).std()
    return (mid - num_std * std).values


def _calc_rsi(close, period):
    """Calculate RSI. Returns numpy array."""
    s = pd.Series(close)
    delta = s.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.rolling(int(period)).mean()
    avg_loss = loss.rolling(int(period)).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.values


class BollingerRSIRevert(ForexStrategyBase):
    """Bollinger Band + RSI mean reversion strategy."""

    strategy_id = 7
    strategy_name = "Bollinger RSI Reversion"
    family = "mean_reversion"

    # Optimizable parameters
    bb_period = 20
    bb_std = 2.0
    rsi_period = 14
    rsi_oversold = 30
    rsi_overbought = 70
    atr_sl_mult = 1.5
    atr_tp_mult = 2.0  # fallback; mid-band TP used via next() override
    time_stop_bars = 12
    exit_variant = "fixed_tp"
    session_filter = False

    def init(self):
        super().init()
        self.bb_mid = self.I(
            _calc_sma, self.data.Close, self.bb_period, overlay=True
        )
        self.bb_upper = self.I(
            _calc_bb_upper, self.data.Close, self.bb_period, self.bb_std,
            overlay=True,
        )
        self.bb_lower = self.I(
            _calc_bb_lower, self.data.Close, self.bb_period, self.bb_std,
            overlay=True,
        )
        self.rsi = self.I(
            _calc_rsi, self.data.Close, self.rsi_period, overlay=False
        )

    def generate_signal(self) -> int:
        if len(self.data) < self.bb_period:
            return 0

        close = self.data.Close[-1]
        rsi_val = self.rsi[-1]
        upper = self.bb_upper[-1]
        lower = self.bb_lower[-1]

        if np.isnan(rsi_val) or np.isnan(upper) or np.isnan(lower):
            return 0

        # Long: close at or below lower band AND RSI oversold
        if close <= lower and rsi_val < self.rsi_oversold:
            return 1

        # Short: close at or above upper band AND RSI overbought
        if close >= upper and rsi_val > self.rsi_overbought:
            return -1

        return 0

    def next(self):
        """Override next() to set TP to Bollinger mid band instead of fixed ATR TP."""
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

        mid_band = self.bb_mid[-1]
        if np.isnan(mid_band):
            return

        sl_distance = self.atr_sl_mult * current_atr
        close = self.data.Close[-1]

        if signal == 1:  # Long
            sl_price = close - sl_distance
            tp_price = mid_band  # target mid band
            # Only enter if mid band is above entry (valid target)
            if tp_price <= close:
                return
            self.buy(sl=sl_price, tp=tp_price)

        elif signal == -1:  # Short
            sl_price = close + sl_distance
            tp_price = mid_band  # target mid band
            # Only enter if mid band is below entry (valid target)
            if tp_price >= close:
                return
            self.sell(sl=sl_price, tp=tp_price)

        self._bars_in_trade = 0
        self._entry_bar = len(self.data) - 1
