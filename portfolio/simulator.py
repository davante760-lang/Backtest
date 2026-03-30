"""
Portfolio simulator: multi-strategy shared-capital simulation.
Enforces position limits, currency exposure caps, correlation filters.
"""
import pandas as pd
import numpy as np
import logging
import config
from portfolio.exposure import calculate_currency_exposure
from portfolio.correlation import get_correlated_pairs

logger = logging.getLogger(__name__)


class PortfolioSimulator:
    """
    Simulate running multiple strategies simultaneously with shared capital.
    """

    def __init__(self, initial_equity: float = None):
        self.equity = initial_equity or config.INITIAL_EQUITY
        self.positions = {}
        self.trades = []
        self.equity_curve = [self.equity]
        self.daily_snapshots = []

    def run(self, strategy_signals: list, data: dict) -> dict:
        """
        Run portfolio simulation with all strategy signals.

        Args:
            strategy_signals: List of dicts with:
                - strategy_id, pair, timeframe
                - trades: list of trade dicts with entry_time, exit_time, direction, etc.
            data: Dict of {(pair, tf): DataFrame}

        Returns:
            dict with portfolio equity curve, trades, and metrics
        """
        # Merge all trade signals into a timeline
        all_events = []
        for sig in strategy_signals:
            sid = sig.get("strategy_id", 0)
            pair = sig.get("pair", "")
            rank = sig.get("rank", 999)

            for trade in sig.get("trades", []):
                all_events.append({
                    "time": trade.get("entry_time"),
                    "type": "entry",
                    "strategy_id": sid,
                    "pair": pair,
                    "direction": trade.get("direction", "long"),
                    "entry_price": trade.get("entry_price", 0),
                    "sl_price": trade.get("sl_price", 0),
                    "tp_price": trade.get("tp_price", 0),
                    "pnl": trade.get("pnl", 0),
                    "exit_time": trade.get("exit_time"),
                    "exit_price": trade.get("exit_price", 0),
                    "rank": rank,
                })

        if not all_events:
            return self._empty_result()

        # Sort by time
        all_events.sort(key=lambda e: e["time"] if e["time"] is not None else pd.Timestamp.min)

        # Process events
        for event in all_events:
            if event["type"] == "entry":
                self._process_entry(event, data)

        return {
            "equity_curve": self.equity_curve,
            "trades": self.trades,
            "final_equity": self.equity,
            "metrics": self._calculate_portfolio_metrics(),
        }

    def _process_entry(self, event, data):
        """Process a trade entry with portfolio constraints."""
        # Check concurrent position limit
        active = {k: v for k, v in self.positions.items() if v.get("active")}
        if len(active) >= config.MAX_CONCURRENT_POSITIONS:
            return

        pair = event["pair"]
        direction = event["direction"]

        # Check currency exposure
        current_exposure = calculate_currency_exposure(
            active, self.equity
        )
        new_exposure = self._projected_exposure(
            current_exposure, pair, direction
        )
        if self._exceeds_currency_cap(new_exposure):
            return

        # Check correlation with existing positions
        correlated = get_correlated_pairs(
            pair, list(active.keys()), data
        )
        if correlated:
            # Only keep if this strategy ranks higher
            for corr_key in correlated:
                corr_pos = active.get(corr_key)
                if corr_pos and corr_pos.get("rank", 999) < event.get("rank", 999):
                    return  # existing position has higher priority

        # Check daily risk budget
        existing_risk = sum(
            v.get("risk_usd", 0) for v in active.values()
        )
        position_risk = self.equity * config.PER_POSITION_RISK_PCT
        if existing_risk + position_risk > self.equity * config.DAILY_PORTFOLIO_RISK_PCT:
            return

        # Open position
        pos_key = f"{event['strategy_id']}_{pair}_{event['time']}"
        self.positions[pos_key] = {
            "active": True,
            "strategy_id": event["strategy_id"],
            "pair": pair,
            "direction": direction,
            "entry_price": event["entry_price"],
            "entry_time": event["time"],
            "exit_time": event["exit_time"],
            "pnl": event["pnl"],
            "risk_usd": position_risk,
            "rank": event.get("rank", 999),
        }

        # Record trade with actual PnL
        self.equity += event["pnl"]
        self.equity_curve.append(self.equity)

        self.trades.append({
            "strategy_id": event["strategy_id"],
            "pair": pair,
            "direction": direction,
            "entry_time": event["time"],
            "exit_time": event["exit_time"],
            "entry_price": event["entry_price"],
            "exit_price": event["exit_price"],
            "pnl": event["pnl"],
            "portfolio_equity_after": self.equity,
        })

        # Mark as closed
        self.positions[pos_key]["active"] = False

    def _projected_exposure(self, current_exposure, pair, direction):
        """Calculate projected currency exposure after adding new position."""
        exposure = current_exposure.copy()
        base, quote = pair.split("_")

        risk = config.PER_POSITION_RISK_PCT
        if direction == "long":
            exposure[base] = exposure.get(base, 0) + risk
            exposure[quote] = exposure.get(quote, 0) - risk
        else:
            exposure[base] = exposure.get(base, 0) - risk
            exposure[quote] = exposure.get(quote, 0) + risk

        return exposure

    def _exceeds_currency_cap(self, exposure):
        """Check if any currency exceeds the exposure cap."""
        for currency, exp in exposure.items():
            if abs(exp) > config.MAX_CURRENCY_EXPOSURE_PCT:
                return True
        return False

    def _calculate_portfolio_metrics(self):
        """Calculate portfolio-level performance metrics."""
        if not self.trades:
            return {}

        pnls = pd.Series([t["pnl"] for t in self.trades])
        eq = pd.Series(self.equity_curve)

        peak = eq.cummax()
        dd = (eq - peak) / peak
        max_dd = dd.min()

        neg = pnls[pnls < 0]
        down_std = neg.std() if len(neg) > 1 else 1e-10
        sortino = pnls.mean() / down_std if down_std > 0 else 0

        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        return {
            "total_trades": len(self.trades),
            "total_pnl": pnls.sum(),
            "final_equity": self.equity,
            "max_drawdown": max_dd,
            "sortino": sortino,
            "win_rate": (pnls > 0).mean(),
            "profit_factor": (
                abs(wins.sum() / losses.sum())
                if len(losses) > 0 and losses.sum() != 0
                else float("inf") if len(wins) > 0 else 0
            ),
            "expectancy": pnls.mean(),
            "calmar": abs(pnls.sum() / max_dd) if max_dd != 0 else 0,
        }

    def _empty_result(self):
        return {
            "equity_curve": [self.equity],
            "trades": [],
            "final_equity": self.equity,
            "metrics": {},
        }
