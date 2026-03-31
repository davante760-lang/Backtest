"""
Base strategy class for the tournament.
Wraps backtesting.py with standard exit menu, anti-lookahead guard,
session filtering, and regime integration.
"""
import pandas as pd
import numpy as np
from backtesting import Strategy
import config
from regime.detector import calculate_atr, calculate_adx


class ForexStrategyBase(Strategy):
    """
    Base class for all single-pair bar-based strategies.

    Subclasses must implement:
        - generate_signal(self) -> returns 1 (long), -1 (short), or 0 (no signal)

    Configuration via class-level parameters (optimizable):
        - atr_sl_mult: ATR multiplier for stop loss
        - atr_tp_mult: ATR multiplier for take profit (fixed TP variant)
        - atr_trail_mult: ATR multiplier for trailing stop
        - atr_period: ATR calculation period
        - time_stop_bars: Maximum bars in trade before forced exit
        - exit_variant: 'fixed_tp' or 'trailing_stop'
        - session_filter: True to only trade during London/NY sessions
        - use_regime_filter: True to check regime before entry
    """

    # Default parameters (overridable by subclass or optimizer)
    atr_sl_mult = config.DEFAULT_ATR_SL_MULT
    atr_tp_mult = config.DEFAULT_ATR_TP_MULT
    atr_trail_mult = config.DEFAULT_ATR_TRAIL_MULT
    atr_period = config.DEFAULT_ATR_PERIOD
    time_stop_bars = config.DEFAULT_TIME_STOP_BARS
    exit_variant = "fixed_tp"  # or "trailing_stop"
    session_filter = False
    use_regime_filter = False

    # Strategy metadata (set by subclass)
    strategy_id = 0
    strategy_name = "Base"
    family = "unknown"

    def init(self):
        """Initialize indicators. Subclasses should call super().init() first."""
        self.atr = self.I(self._calc_atr, self.data.High, self.data.Low,
                          self.data.Close, self.atr_period, overlay=False)
        self._bars_in_trade = 0
        self._trail_price = None
        self._entry_bar = 0

    def _calc_atr(self, high, low, close, period):
        """Calculate ATR as a numpy array for backtesting.py I() wrapper."""
        h = pd.Series(high)
        l = pd.Series(low)
        c = pd.Series(close)
        prev_c = c.shift(1)

        tr = pd.concat([
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ], axis=1).max(axis=1)

        return tr.rolling(int(period)).mean().values

    def generate_signal(self) -> int:
        """
        Generate trading signal. Must be overridden by subclass.
        Returns: 1 (long), -1 (short), 0 (no signal)
        """
        raise NotImplementedError

    def next(self):
        """Main trading logic called on each bar."""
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

        # Get current ATR for sizing
        current_atr = self.atr[-1]
        if np.isnan(current_atr) or current_atr <= 0:
            return

        # Calculate stop loss distance
        sl_distance = self.atr_sl_mult * current_atr

        if signal == 1:  # Long
            sl_price = self.data.Close[-1] - sl_distance
            if self.exit_variant == "fixed_tp":
                tp_price = self.data.Close[-1] + self.atr_tp_mult * current_atr
                self.buy(sl=sl_price, tp=tp_price)
            else:
                self.buy(sl=sl_price)
                self._trail_price = self.data.Close[-1]

        elif signal == -1:  # Short
            sl_price = self.data.Close[-1] + sl_distance
            if self.exit_variant == "fixed_tp":
                tp_price = self.data.Close[-1] - self.atr_tp_mult * current_atr
                self.sell(sl=sl_price, tp=tp_price)
            else:
                self.sell(sl=sl_price)
                self._trail_price = self.data.Close[-1]

        self._bars_in_trade = 0
        self._entry_bar = len(self.data) - 1

    def _get_active_trade(self):
        """Get the current active trade (backtesting.py v0.6.5 compatible)."""
        if self.trades:
            return self.trades[-1]
        return None

    def _manage_position(self):
        """Manage open position: trailing stop and time stop."""
        trade = self._get_active_trade()

        # Time stop — close if not in profit after N bars
        if self.time_stop_bars and self._bars_in_trade >= self.time_stop_bars:
            if trade:
                entry = trade.entry_price
                if self.position.is_long and self.data.Close[-1] <= entry:
                    self.position.close()
                    return
                elif self.position.is_short and self.data.Close[-1] >= entry:
                    self.position.close()
                    return
            else:
                # No trade reference, just close
                self.position.close()
                return

        # Trailing stop (only for trailing_stop variant)
        if self.exit_variant == "trailing_stop" and self._trail_price is not None:
            current_atr = self.atr[-1]
            if np.isnan(current_atr):
                return

            trail_dist = self.atr_trail_mult * current_atr

            if trade and self.position.is_long:
                if self.data.High[-1] > self._trail_price:
                    self._trail_price = self.data.High[-1]
                new_sl = self._trail_price - trail_dist
                current_sl = trade.sl if trade.sl else 0
                if new_sl > current_sl:
                    trade.sl = new_sl

            elif trade and self.position.is_short:
                if self.data.Low[-1] < self._trail_price:
                    self._trail_price = self.data.Low[-1]
                new_sl = self._trail_price + trail_dist
                current_sl = trade.sl if trade.sl else float('inf')
                if new_sl < current_sl:
                    trade.sl = new_sl

    def _is_active_session(self) -> bool:
        """Check if current bar is in London or NY session."""
        if "session" in self.data.df.columns:
            idx = len(self.data) - 1
            if idx < len(self.data.df):
                session = self.data.df.iloc[idx].get("session", "")
                return session in ("london", "new_york", "london_ny")
        return True  # default to allowing if no session data

    def _get_d1_feature(self, column: str):
        """
        Get a D1-based feature value for the current bar.
        ANTI-LOOKAHEAD: Only returns value from the last CLOSED D1 bar.
        """
        col_name = f"d1_{column}"
        if col_name in self.data.df.columns:
            idx = len(self.data) - 1
            if idx < len(self.data.df):
                val = self.data.df.iloc[idx][col_name]
                return val
        return None


class CustomStrategyBase:
    """
    Base class for strategies that don't use backtesting.py
    (cross-pair strategies like carry and currency momentum).
    """

    strategy_id = 0
    strategy_name = "Custom Base"
    family = "unknown"

    def __init__(self, data: dict, equity: float = None):
        """
        Args:
            data: dict of {pair: DataFrame} with normalized OHLCV data
            equity: Starting equity
        """
        self.data = data
        self.equity = equity or config.INITIAL_EQUITY
        self.trades = []
        self.equity_curve = []

    def run(self) -> dict:
        """
        Run the strategy. Must be overridden by subclass.
        Returns dict with trades, equity_curve, and metrics.
        """
        raise NotImplementedError

    def _calculate_metrics(self, trades: list, equity_curve: list) -> dict:
        """Calculate standard performance metrics from trade list."""
        if not trades:
            return self._empty_metrics()

        pnls = [t["pnl"] for t in trades]
        pnl_series = pd.Series(pnls)

        wins = pnl_series[pnl_series > 0]
        losses = pnl_series[pnl_series <= 0]

        # Equity curve drawdown
        eq = pd.Series(equity_curve)
        peak = eq.cummax()
        dd = (eq - peak) / peak
        max_dd = dd.min()

        # Sortino
        neg_returns = pnl_series[pnl_series < 0]
        downside_std = neg_returns.std() if len(neg_returns) > 1 else 1e-10
        sortino = (pnl_series.mean() / downside_std) if downside_std > 0 else 0

        return {
            "total_trades": len(trades),
            "total_pnl": pnl_series.sum(),
            "win_rate": (pnl_series > 0).mean(),
            "avg_win": wins.mean() if len(wins) > 0 else 0,
            "avg_loss": losses.mean() if len(losses) > 0 else 0,
            "profit_factor": (
                abs(wins.sum() / losses.sum())
                if len(losses) > 0 and losses.sum() != 0
                else float("inf") if len(wins) > 0 else 0
            ),
            "expectancy": pnl_series.mean(),
            "max_drawdown": max_dd,
            "sortino": sortino,
            "max_consecutive_losses": self._max_consecutive(pnl_series, negative=True),
        }

    def _max_consecutive(self, series, negative=True):
        if negative:
            mask = series <= 0
        else:
            mask = series > 0

        groups = (~mask).cumsum()
        if mask.sum() == 0:
            return 0
        return mask.groupby(groups).sum().max()

    def _empty_metrics(self):
        return {
            "total_trades": 0, "total_pnl": 0, "win_rate": 0,
            "avg_win": 0, "avg_loss": 0, "profit_factor": 0,
            "expectancy": 0, "max_drawdown": 0, "sortino": 0,
            "max_consecutive_losses": 0,
        }
