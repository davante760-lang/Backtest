"""
Strategy 13: Currency Momentum (Cross-Sectional)
Rank all 18 pairs by trailing 1-month return. Long top 3, short bottom 3.
Rebalance weekly on D1. ATR stop 3x on D1.

Includes currency-level decomposition to avoid hidden concentration.
Custom strategy (not backtesting.py).
"""
import pandas as pd
import numpy as np
import config
from strategies.base import CustomStrategyBase
from regime.detector import calculate_atr


# Currency decomposition: each pair contributes half signal to each constituent
CURRENCY_PAIRS_MAP = {
    "EUR_USD": ("EUR", "USD"),
    "GBP_USD": ("GBP", "USD"),
    "USD_JPY": ("USD", "JPY"),
    "USD_CHF": ("USD", "CHF"),
    "AUD_USD": ("AUD", "USD"),
    "USD_CAD": ("USD", "CAD"),
    "NZD_USD": ("NZD", "USD"),
    "EUR_GBP": ("EUR", "GBP"),
    "EUR_AUD": ("EUR", "AUD"),
    "EUR_CAD": ("EUR", "CAD"),
    "EUR_NZD": ("EUR", "NZD"),
    "GBP_JPY": ("GBP", "JPY"),
    "GBP_AUD": ("GBP", "AUD"),
    "GBP_CAD": ("GBP", "CAD"),
    "AUD_NZD": ("AUD", "NZD"),
    "AUD_JPY": ("AUD", "JPY"),
    "CAD_JPY": ("CAD", "JPY"),
    "NZD_JPY": ("NZD", "JPY"),
}


class CurrencyMomentumStrategy(CustomStrategyBase):

    strategy_id = 13
    strategy_name = "Currency Momentum"
    family = "cross_sectional"

    def __init__(self, data: dict, equity: float = None,
                 top_n: int = 3, lookback_days: int = 21,
                 atr_sl_mult: float = 3.0, rebalance_days: int = 5):
        super().__init__(data, equity)
        self.top_n = top_n
        self.lookback_days = lookback_days
        self.atr_sl_mult = atr_sl_mult
        self.rebalance_days = rebalance_days

    def run(self) -> dict:
        # Organize D1 data by pair
        pair_data = {}
        for key, df in self.data.items():
            if isinstance(key, tuple):
                pair_name, tf = key
                if tf != "D1":
                    continue
            else:
                pair_name = key
            pair_data[pair_name] = df

        if not pair_data:
            return {"trades": [], "equity_curve": [self.equity],
                    "metrics": self._empty_metrics()}

        # Find common dates
        all_dates = None
        for df in pair_data.values():
            dates = set(df.index)
            all_dates = dates if all_dates is None else all_dates & dates

        common_dates = sorted(all_dates)
        if len(common_dates) < self.lookback_days + 10:
            return {"trades": [], "equity_curve": [self.equity],
                    "metrics": self._empty_metrics()}

        equity = self.equity
        positions = {}
        equity_curve = [equity]
        days_since_rebalance = self.rebalance_days  # trigger immediately

        for i, date in enumerate(common_dates):
            if i < self.lookback_days:
                equity_curve.append(equity)
                continue

            days_since_rebalance += 1

            # Rebalance
            if days_since_rebalance >= self.rebalance_days:
                days_since_rebalance = 0

                # Close existing positions
                for pair_name, pos in list(positions.items()):
                    if pair_name in pair_data and date in pair_data[pair_name].index:
                        exit_price = pair_data[pair_name].loc[date, "Close"]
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
                            "exit_time": date,
                            "pnl": pnl,
                            "exit_reason": "rebalance",
                            "strategy_id": self.strategy_id,
                        })
                positions.clear()

                # Calculate 1-month returns and currency scores
                returns = {}
                for pair_name, df in pair_data.items():
                    if date not in df.index:
                        continue
                    lookback_idx = max(0, df.index.get_loc(date) - self.lookback_days)
                    past_price = df.iloc[lookback_idx]["Close"]
                    current_price = df.loc[date, "Close"]
                    if past_price > 0:
                        returns[pair_name] = (current_price - past_price) / past_price

                if len(returns) < 6:
                    equity_curve.append(equity)
                    continue

                # Currency-level decomposition
                currency_scores = {}
                for pair_name, ret in returns.items():
                    if pair_name in CURRENCY_PAIRS_MAP:
                        base, quote = CURRENCY_PAIRS_MAP[pair_name]
                        # Positive return means base strengthened vs quote
                        currency_scores[base] = currency_scores.get(base, [])
                        currency_scores[base].append(ret / 2)
                        currency_scores[quote] = currency_scores.get(quote, [])
                        currency_scores[quote].append(-ret / 2)

                avg_scores = {
                    c: np.mean(scores) for c, scores in currency_scores.items()
                }
                sorted_currencies = sorted(
                    avg_scores.items(), key=lambda x: x[1], reverse=True
                )

                strong = [c[0] for c in sorted_currencies[:self.top_n]]
                weak = [c[0] for c in sorted_currencies[-self.top_n:]]

                # Build pair basket from currency signals
                risk_per_position = equity * config.PER_POSITION_RISK_PCT

                for pair_name in returns.keys():
                    if pair_name not in CURRENCY_PAIRS_MAP:
                        continue
                    base, quote = CURRENCY_PAIRS_MAP[pair_name]

                    direction = None
                    if base in strong and quote in weak:
                        direction = "long"
                    elif base in weak and quote in strong:
                        direction = "short"

                    if direction and pair_name in pair_data and date in pair_data[pair_name].index:
                        df = pair_data[pair_name]
                        price = df.loc[date, "Close"]
                        atr_series = calculate_atr(df.loc[:date])
                        if len(atr_series) > 0 and not pd.isna(atr_series.iloc[-1]):
                            atr_val = atr_series.iloc[-1]
                            sl_dist = self.atr_sl_mult * atr_val
                            size = int(risk_per_position / sl_dist) if sl_dist > 0 else 0
                            size = max(size, config.MIN_LOT_SIZE)

                            sl = price - sl_dist if direction == "long" else price + sl_dist
                            positions[pair_name] = {
                                "direction": direction,
                                "entry_price": price,
                                "sl": sl,
                                "size": size,
                                "entry_time": date,
                            }

            # Check stop losses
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
                        "exit_reason": "stop_loss",
                        "strategy_id": self.strategy_id,
                    })
                    del positions[pair_name]

            equity_curve.append(equity)

        # Close remaining
        if common_dates:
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
