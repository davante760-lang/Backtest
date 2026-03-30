"""
Slippage model: baseline + high-volatility adverse slippage.
Signal decay testing for latency sensitivity.
"""
import pandas as pd
import numpy as np
import config


class SlippageModel:
    """Calculate adverse slippage per trade."""

    def __init__(self, baseline_pips: float = None):
        self.baseline_pips = baseline_pips or config.SLIPPAGE_BASELINE

    def get_slippage_pips(self, pair: str, timestamp: pd.Timestamp,
                           df: pd.DataFrame = None) -> float:
        """
        Get adverse slippage in pips.

        Baseline: 0.5 pip on all market/stop orders.
        High-vol: 1.0 pip when ATR > 2x 20-period average.
        """
        if df is not None and len(df) > 20:
            atr = self._calculate_atr(df, 14)
            atr_sma = atr.rolling(20).mean()

            idx = df.index.get_indexer([timestamp], method="nearest")[0]
            if 0 <= idx < len(atr) and 0 <= idx < len(atr_sma):
                current_atr = atr.iloc[idx]
                avg_atr = atr_sma.iloc[idx]
                if pd.notna(avg_atr) and avg_atr > 0:
                    if current_atr > config.HIGH_VOL_ATR_MULTIPLIER * avg_atr:
                        return config.SLIPPAGE_HIGH_VOL

        return self.baseline_pips

    def apply_slippage(self, price: float, direction: str,
                        slippage_pips: float, pair: str) -> float:
        """
        Apply adverse slippage to fill price.
        Long entry: fill higher. Short entry: fill lower.
        Long exit (sell): fill lower. Short exit (buy to cover): fill higher.
        For stop losses, always adverse.
        """
        slip = slippage_pips * config.pip_size(pair)

        if direction == "long_entry" or direction == "short_exit":
            return price + slip  # pay more
        else:
            return price - slip  # receive less

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high = df["High"]
        low = df["Low"]
        close = df["Close"]
        prev_close = close.shift(1)

        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)

        return tr.rolling(period).mean()


def run_signal_decay_test(strategy_results: list, delay_bars: int = 1) -> dict:
    """
    Test if a strategy is latency-sensitive by delaying entry by N bars.

    Args:
        strategy_results: List of trade dicts with 'entry_bar_index' and 'pnl'
        delay_bars: Number of bars to delay entry

    Returns:
        dict with original and delayed profit, and whether it's latency sensitive
    """
    if not strategy_results:
        return {
            "original_profit": 0,
            "delayed_profit": 0,
            "profit_drop_pct": 0,
            "is_latency_sensitive": False,
        }

    original_profit = sum(t.get("pnl", 0) for t in strategy_results)

    # Delayed profit is calculated by the walk-forward engine
    # This function just evaluates the results
    delayed_profit = sum(t.get("delayed_pnl", 0) for t in strategy_results)

    if original_profit <= 0:
        return {
            "original_profit": original_profit,
            "delayed_profit": delayed_profit,
            "profit_drop_pct": 1.0,
            "is_latency_sensitive": True,
        }

    drop = 1.0 - (delayed_profit / original_profit) if original_profit > 0 else 1.0

    return {
        "original_profit": original_profit,
        "delayed_profit": delayed_profit,
        "profit_drop_pct": drop,
        "is_latency_sensitive": drop > config.SIGNAL_DECAY_PROFIT_DROP_THRESHOLD,
    }
