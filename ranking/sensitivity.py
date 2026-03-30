"""
Sensitivity analysis: slippage sensitivity matrix and signal decay analysis.
"""
import pandas as pd
import numpy as np
import logging
import config

logger = logging.getLogger(__name__)


def slippage_sensitivity(strategy_results: list, slippage_levels: list = None) -> pd.DataFrame:
    """
    Test rankings under different slippage assumptions.
    Flag strategies that drop out of top tier under 1.0 pip slippage.

    Args:
        strategy_results: List of strategy result dicts with oos_trades
        slippage_levels: List of slippage levels to test (pips)

    Returns:
        DataFrame with strategy rankings at each slippage level
    """
    if slippage_levels is None:
        slippage_levels = config.SLIPPAGE_SENSITIVITY_LEVELS

    records = []

    for result in strategy_results:
        sid = result.get("strategy_id", 0)
        name = config.STRATEGY_NAMES.get(sid, f"Strategy {sid}")
        oos_trades = result.get("oos_trades", [])

        if not oos_trades:
            continue

        pnls = np.array([t.get("pnl", 0) for t in oos_trades])

        for slip in slippage_levels:
            # Adjust PnL for additional slippage (round-trip)
            # Each trade pays additional slippage on entry and exit
            pair = oos_trades[0].get("pair", "EUR_USD")
            pip_val = config.pip_size(pair)
            slip_cost = slip * pip_val * 2  # round trip, per unit

            # Approximate: subtract flat cost per trade
            adjusted_pnls = pnls - slip_cost * 10000  # rough lot adjustment

            sortino = _calc_sortino(adjusted_pnls)
            expectancy = adjusted_pnls.mean()
            pf = _calc_profit_factor(adjusted_pnls)

            records.append({
                "strategy_id": sid,
                "strategy_name": name,
                "slippage_pips": slip,
                "sortino": sortino,
                "expectancy": expectancy,
                "profit_factor": pf,
                "total_pnl": adjusted_pnls.sum(),
                "still_profitable": adjusted_pnls.sum() > 0,
            })

    df = pd.DataFrame(records)

    # Flag fragile strategies
    if not df.empty:
        for sid in df["strategy_id"].unique():
            strat_df = df[df["strategy_id"] == sid]

            base_rank = strat_df[strat_df["slippage_pips"] == 0.5]["sortino"].values
            high_slip = strat_df[strat_df["slippage_pips"] == 1.0]["sortino"].values

            if len(base_rank) > 0 and len(high_slip) > 0:
                if high_slip[0] <= 0 and base_rank[0] > 0:
                    df.loc[
                        (df["strategy_id"] == sid) & (df["slippage_pips"] == 1.0),
                        "fragile"
                    ] = True

    return df


def signal_decay_analysis(results: list) -> pd.DataFrame:
    """
    Analyze signal decay for top strategies.
    Strategies with >40% profit drop on 1-bar delay are latency sensitive.
    """
    records = []

    for result in results:
        sid = result.get("strategy_id", 0)
        name = config.STRATEGY_NAMES.get(sid, f"Strategy {sid}")
        decay = result.get("signal_decay", {})

        records.append({
            "strategy_id": sid,
            "strategy_name": name,
            "original_profit": decay.get("original_profit", 0),
            "delayed_profit": decay.get("delayed_profit", 0),
            "profit_drop_pct": decay.get("profit_drop_pct", 0),
            "is_latency_sensitive": decay.get("is_latency_sensitive", False),
        })

    return pd.DataFrame(records)


def _calc_sortino(pnls):
    neg = pnls[pnls < 0]
    down_std = neg.std() if len(neg) > 1 else 1e-10
    return pnls.mean() / down_std if down_std > 0 else 0


def _calc_profit_factor(pnls):
    wins = pnls[pnls > 0].sum()
    losses = abs(pnls[pnls <= 0].sum())
    if losses == 0:
        return float("inf") if wins > 0 else 0
    return wins / losses
