"""
Strategy 12: Simple Carry
Rank pairs by swap rate differential. Long top 3 highest-carry, short bottom 3.
Rebalance monthly on D1. ATR stop 3x on D1.
Custom strategy (not backtesting.py).
"""
import pandas as pd
import numpy as np
import config
from strategies.base import CustomStrategyBase
from execution.swap_model import SwapModel
from regime.detector import calculate_atr


class CarryStrategy(CustomStrategyBase):

    strategy_id = 12
    strategy_name = "Simple Carry"
    family = "carry"

    def __init__(self, data: dict, equity: float = None,
                 top_n: int = 3, atr_sl_mult: float = 3.0,
                 rebalance_freq: str = "MS"):
        super().__init__(data, equity)
        self.top_n = top_n
        self.atr_sl_mult = atr_sl_mult
        self.rebalance_freq = rebalance_freq
        self.swap_model = SwapModel()

    def run(self) -> dict:
        """Run carry strategy across all pairs."""
        # Get carry rankings
        carry_df = self.swap_model.get_carry_rankings()
        top_longs = carry_df.head(self.top_n)["pair"].tolist()
        top_shorts = carry_df.tail(self.top_n)["pair"].tolist()

        # Find common date range across all pairs
        all_dates = None
        pair_data = {}
        for pair, df in self.data.items():
            if isinstance(pair, tuple):
                pair_name = pair[0]
                tf = pair[1]
                if tf != "D1":
                    continue
            else:
                pair_name = pair
                tf = "D1"

            pair_data[pair_name] = df

            if all_dates is None:
                all_dates = set(df.index)
            else:
                all_dates &= set(df.index)

        if not all_dates or not pair_data:
            return {"trades": [], "equity_curve": [self.equity],
                    "metrics": self._empty_metrics()}

        common_dates = sorted(all_dates)
        if not common_dates:
            return {"trades": [], "equity_curve": [self.equity],
                    "metrics": self._empty_metrics()}

        # Generate rebalance dates (monthly)
        date_series = pd.DatetimeIndex(common_dates)
        rebalance_dates = date_series[
            date_series.to_series().diff().dt.days.fillna(32) >= 28
        ]
        if len(rebalance_dates) == 0:
            rebalance_dates = date_series[::20]  # fallback: every ~20 trading days

        equity = self.equity
        positions = {}  # pair -> {direction, entry_price, sl, size}
        equity_curve = [equity]

        for i, date in enumerate(common_dates):
            # Check if rebalance day
            if date in rebalance_dates:
                # Close all existing positions
                for pair_name, pos in list(positions.items()):
                    if pair_name in pair_data:
                        df = pair_data[pair_name]
                        if date in df.index:
                            exit_price = df.loc[date, "Close"]
                            pnl = self._calc_pnl(
                                pos["direction"], pos["entry_price"],
                                exit_price, pair_name, pos["size"]
                            )
                            swap = self.swap_model.calculate_swap_cost(
                                pair_name, pos["direction"],
                                pos["entry_time"], date,
                                pos["size"]
                            )
                            pnl += swap["total_swap_usd"]
                            equity += pnl

                            self.trades.append({
                                "pair": pair_name,
                                "direction": pos["direction"],
                                "entry_price": pos["entry_price"],
                                "exit_price": exit_price,
                                "entry_time": pos["entry_time"],
                                "exit_time": date,
                                "pnl": pnl,
                                "swap_cost": swap["total_swap_usd"],
                                "exit_reason": "rebalance",
                                "strategy_id": self.strategy_id,
                            })

                positions.clear()

                # Open new positions
                risk_per_position = equity * config.PER_POSITION_RISK_PCT

                for pair_name in top_longs:
                    if pair_name in pair_data and date in pair_data[pair_name].index:
                        df = pair_data[pair_name]
                        price = df.loc[date, "Close"]
                        atr_series = calculate_atr(df.loc[:date])
                        if len(atr_series) > 0 and not pd.isna(atr_series.iloc[-1]):
                            atr_val = atr_series.iloc[-1]
                            sl_dist = self.atr_sl_mult * atr_val
                            size = int(risk_per_position / sl_dist) if sl_dist > 0 else 0
                            size = max(size, config.MIN_LOT_SIZE)

                            positions[pair_name] = {
                                "direction": "long",
                                "entry_price": price,
                                "sl": price - sl_dist,
                                "size": size,
                                "entry_time": date,
                            }

                for pair_name in top_shorts:
                    if pair_name in pair_data and date in pair_data[pair_name].index:
                        df = pair_data[pair_name]
                        price = df.loc[date, "Close"]
                        atr_series = calculate_atr(df.loc[:date])
                        if len(atr_series) > 0 and not pd.isna(atr_series.iloc[-1]):
                            atr_val = atr_series.iloc[-1]
                            sl_dist = self.atr_sl_mult * atr_val
                            size = int(risk_per_position / sl_dist) if sl_dist > 0 else 0
                            size = max(size, config.MIN_LOT_SIZE)

                            positions[pair_name] = {
                                "direction": "short",
                                "entry_price": price,
                                "sl": price + sl_dist,
                                "size": size,
                                "entry_time": date,
                            }

            # Check stop losses for active positions
            for pair_name, pos in list(positions.items()):
                if pair_name not in pair_data or date not in pair_data[pair_name].index:
                    continue
                bar = pair_data[pair_name].loc[date]

                sl_hit = False
                if pos["direction"] == "long" and bar["Low"] <= pos["sl"]:
                    sl_hit = True
                elif pos["direction"] == "short" and bar["High"] >= pos["sl"]:
                    sl_hit = True

                if sl_hit:
                    pnl = self._calc_pnl(
                        pos["direction"], pos["entry_price"],
                        pos["sl"], pair_name, pos["size"]
                    )
                    equity += pnl
                    self.trades.append({
                        "pair": pair_name,
                        "direction": pos["direction"],
                        "entry_price": pos["entry_price"],
                        "exit_price": pos["sl"],
                        "entry_time": pos["entry_time"],
                        "exit_time": date,
                        "pnl": pnl,
                        "swap_cost": 0,
                        "exit_reason": "stop_loss",
                        "strategy_id": self.strategy_id,
                    })
                    del positions[pair_name]

            equity_curve.append(equity)

        # Close remaining positions at end
        last_date = common_dates[-1]
        for pair_name, pos in positions.items():
            if pair_name in pair_data and last_date in pair_data[pair_name].index:
                exit_price = pair_data[pair_name].loc[last_date, "Close"]
                pnl = self._calc_pnl(
                    pos["direction"], pos["entry_price"],
                    exit_price, pair_name, pos["size"]
                )
                equity += pnl
                self.trades.append({
                    "pair": pair_name,
                    "direction": pos["direction"],
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "entry_time": pos["entry_time"],
                    "exit_time": last_date,
                    "pnl": pnl,
                    "exit_reason": "end_of_data",
                    "strategy_id": self.strategy_id,
                })

        self.equity_curve = equity_curve
        metrics = self._calculate_metrics(self.trades, equity_curve)

        return {
            "trades": self.trades,
            "equity_curve": equity_curve,
            "metrics": metrics,
        }

    def _calc_pnl(self, direction, entry, exit_price, pair, size):
        ps = config.pip_size(pair)
        if direction == "long":
            pips = (exit_price - entry) / ps
        else:
            pips = (entry - exit_price) / ps
        return pips * ps * size
