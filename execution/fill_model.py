"""
Fill model: next-bar-open fill with worst-case intrabar rule.
When both SL and TP are within same bar's range, assume SL was hit.
"""
import pandas as pd
import numpy as np
import config


class FillModel:
    """Determine fill prices and handle intrabar ambiguity."""

    def get_fill_price(self, df: pd.DataFrame, signal_bar_idx: int,
                        direction: str) -> dict:
        """
        Get fill price for a signal generated at signal_bar_idx.
        Fill occurs at next bar's open.

        Returns:
            dict with fill_price, fill_bar_idx, fill_time
        """
        fill_idx = signal_bar_idx + 1
        if fill_idx >= len(df):
            return None

        return {
            "fill_price": df.iloc[fill_idx]["Open"],
            "fill_bar_idx": fill_idx,
            "fill_time": df.index[fill_idx],
        }

    def check_intrabar_sl_tp(self, bar: pd.Series, entry_price: float,
                               direction: str, sl_price: float,
                               tp_price: float) -> str:
        """
        Worst-case intrabar rule: if both SL and TP are within the bar's
        range, assume SL was hit first.

        Args:
            bar: OHLC bar
            entry_price: entry price
            direction: 'long' or 'short'
            sl_price: stop loss price
            tp_price: take profit price

        Returns:
            'sl_hit', 'tp_hit', 'trailing_update', or 'hold'
        """
        high = bar["High"]
        low = bar["Low"]

        if direction == "long":
            sl_hit = low <= sl_price
            tp_hit = high >= tp_price if tp_price else False
        else:  # short
            sl_hit = high >= sl_price
            tp_hit = low <= tp_price if tp_price else False

        # Worst-case rule: if both hit, SL wins
        if sl_hit and tp_hit:
            return "sl_hit"
        if sl_hit:
            return "sl_hit"
        if tp_hit:
            return "tp_hit"

        return "hold"

    def simulate_trade(self, df: pd.DataFrame, entry_idx: int,
                        direction: str, entry_price: float,
                        sl_price: float, tp_price: float = None,
                        trail_atr_mult: float = None,
                        time_stop_bars: int = None,
                        atr_series: pd.Series = None) -> dict:
        """
        Simulate a single trade bar-by-bar from entry to exit.

        Returns dict with:
            - exit_price, exit_time, exit_reason, exit_idx
            - bars_held, pnl_price
        """
        if entry_idx >= len(df):
            return None

        current_sl = sl_price
        best_price = entry_price
        bars_held = 0

        for i in range(entry_idx + 1, len(df)):
            bar = df.iloc[i]
            bars_held += 1

            # Time stop
            if time_stop_bars and bars_held >= time_stop_bars:
                return self._make_exit(
                    df, i, bar["Close"], entry_price, direction,
                    "time_stop", bars_held, entry_idx
                )

            # Update trailing stop
            if trail_atr_mult and atr_series is not None:
                atr_val = atr_series.iloc[i] if i < len(atr_series) else None
                if atr_val and not pd.isna(atr_val):
                    trail_dist = trail_atr_mult * atr_val
                    if direction == "long":
                        if bar["High"] > best_price:
                            best_price = bar["High"]
                        new_sl = best_price - trail_dist
                        current_sl = max(current_sl, new_sl)
                    else:
                        if bar["Low"] < best_price:
                            best_price = bar["Low"]
                        new_sl = best_price + trail_dist
                        current_sl = min(current_sl, new_sl)

            # Check SL/TP
            result = self.check_intrabar_sl_tp(
                bar, entry_price, direction, current_sl, tp_price
            )

            if result == "sl_hit":
                exit_price = current_sl
                return self._make_exit(
                    df, i, exit_price, entry_price, direction,
                    "stop_loss", bars_held, entry_idx
                )
            elif result == "tp_hit":
                exit_price = tp_price
                return self._make_exit(
                    df, i, exit_price, entry_price, direction,
                    "take_profit", bars_held, entry_idx
                )

        # End of data
        last_bar = df.iloc[-1]
        return self._make_exit(
            df, len(df) - 1, last_bar["Close"], entry_price, direction,
            "end_of_data", bars_held, entry_idx
        )

    def _make_exit(self, df, exit_idx, exit_price, entry_price,
                    direction, reason, bars_held, entry_idx):
        if direction == "long":
            pnl_price = exit_price - entry_price
        else:
            pnl_price = entry_price - exit_price

        return {
            "exit_price": exit_price,
            "exit_time": df.index[exit_idx],
            "exit_idx": exit_idx,
            "exit_reason": reason,
            "bars_held": bars_held,
            "pnl_price": pnl_price,
            "entry_idx": entry_idx,
            "entry_time": df.index[entry_idx],
            "entry_price": entry_price,
            "direction": direction,
        }
