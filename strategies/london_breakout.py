"""
Strategy 14: London Breakout
At London open (DST-aware), calculate Asian session range.
Long on break above Asian high, short below Asian low.
ATR stop 1.0x, target 1.5x Asian range. Valid until midday London only.
One trade per day max.
"""
import pandas as pd
import numpy as np
from strategies.base import ForexStrategyBase
import config


def _calc_atr(high, low, close, period):
    h, l, c = pd.Series(high), pd.Series(low), pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(int(period)).mean().values


class LondonBreakout(ForexStrategyBase):

    strategy_id = 14
    strategy_name = "London Breakout"
    family = "session"

    # Parameters
    atr_sl_mult = 1.0
    range_tp_mult = 1.5
    atr_period = 14

    def init(self):
        super().init()
        self._traded_today = None
        self._asian_high = None
        self._asian_low = None

    def generate_signal(self) -> int:
        if len(self.data) < 30:
            return 0

        # Check session - only trade at London open
        current_session = None
        if "session" in self.data.df.columns:
            idx = len(self.data) - 1
            if idx < len(self.data.df):
                current_session = self.data.df.iloc[idx].get("session", "")

        if current_session not in ("london", "london_ny"):
            return 0

        # Check if already traded today
        current_date = self.data.index[-1]
        if hasattr(current_date, 'date'):
            today = current_date.date()
        else:
            today = current_date

        if self._traded_today == today:
            return 0

        # Find Asian session range (look back to find tokyo/off_hours bars)
        if "session" not in self.data.df.columns:
            return 0

        idx = len(self.data) - 1
        asian_highs = []
        asian_lows = []

        # Look back up to 12 bars (covers Asian session on H1)
        for j in range(max(0, idx - 12), idx):
            if j < len(self.data.df):
                bar_session = self.data.df.iloc[j].get("session", "")
                if bar_session in ("tokyo", "off_hours"):
                    asian_highs.append(self.data.df.iloc[j]["High"])
                    asian_lows.append(self.data.df.iloc[j]["Low"])

        if not asian_highs or not asian_lows:
            return 0

        self._asian_high = max(asian_highs)
        self._asian_low = min(asian_lows)

        close = self.data.Close[-1]

        if close > self._asian_high:
            self._traded_today = today
            return 1
        elif close < self._asian_low:
            self._traded_today = today
            return -1

        return 0

    def next(self):
        if self.position:
            self._bars_in_trade += 1
            # Check midday London cutoff (roughly 4-5 hours after London open)
            if self._bars_in_trade >= 5:  # ~5 hours on H1
                self.position.close()
                return
            self._manage_position()
            return

        signal = self.generate_signal()
        if signal == 0:
            return

        current_atr = self.atr[-1]
        if np.isnan(current_atr) or current_atr <= 0:
            return

        asian_range = self._asian_high - self._asian_low
        if asian_range <= 0:
            return

        sl_distance = self.atr_sl_mult * current_atr
        tp_distance = self.range_tp_mult * asian_range

        if signal == 1:
            sl_price = self.data.Close[-1] - sl_distance
            tp_price = self.data.Close[-1] + tp_distance
            self.buy(sl=sl_price, tp=tp_price)
        elif signal == -1:
            sl_price = self.data.Close[-1] + sl_distance
            tp_price = self.data.Close[-1] - tp_distance
            self.sell(sl=sl_price, tp=tp_price)

        self._bars_in_trade = 0
