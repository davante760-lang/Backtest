"""
Currency-level exposure decomposition and heatmap generation.
"""
import pandas as pd
import numpy as np
import config


def calculate_currency_exposure(positions: dict, equity: float) -> dict:
    """
    Calculate net currency exposure from open positions.
    Decomposes each pair into its constituent currencies.

    Args:
        positions: Dict of {key: position_dict} with pair, direction, risk_usd
        equity: Current account equity

    Returns:
        Dict of {currency: net_exposure_as_pct_of_equity}
    """
    exposure = {}

    for key, pos in positions.items():
        if not pos.get("active", False):
            continue

        pair = pos.get("pair", "")
        if "_" not in pair:
            continue

        base, quote = pair.split("_")
        direction = pos.get("direction", "long")
        risk = pos.get("risk_usd", 0) / equity if equity > 0 else 0

        if direction == "long":
            exposure[base] = exposure.get(base, 0) + risk
            exposure[quote] = exposure.get(quote, 0) - risk
        else:
            exposure[base] = exposure.get(base, 0) - risk
            exposure[quote] = exposure.get(quote, 0) + risk

    return exposure


def build_exposure_timeline(trades: list, equity_curve: list) -> pd.DataFrame:
    """
    Build a timeline of currency exposure from trade history.
    Used for generating the exposure heatmap.

    Returns DataFrame with columns for each currency showing net exposure over time.
    """
    if not trades:
        return pd.DataFrame()

    # Collect all unique timestamps
    all_times = set()
    for t in trades:
        if t.get("entry_time"):
            all_times.add(t["entry_time"])
        if t.get("exit_time"):
            all_times.add(t["exit_time"])

    if not all_times:
        return pd.DataFrame()

    sorted_times = sorted(all_times)

    # For each timestamp, calculate net exposure
    currencies = set()
    for t in trades:
        pair = t.get("pair", "")
        if "_" in pair:
            base, quote = pair.split("_")
            currencies.add(base)
            currencies.add(quote)

    records = []
    for ts in sorted_times:
        # Find active positions at this time
        exposure = {}
        for t in trades:
            entry = t.get("entry_time")
            exit_t = t.get("exit_time")
            if entry and exit_t and entry <= ts < exit_t:
                pair = t.get("pair", "")
                if "_" not in pair:
                    continue
                base, quote = pair.split("_")
                direction = t.get("direction", "long")

                if direction == "long":
                    exposure[base] = exposure.get(base, 0) + 1
                    exposure[quote] = exposure.get(quote, 0) - 1
                else:
                    exposure[base] = exposure.get(base, 0) - 1
                    exposure[quote] = exposure.get(quote, 0) + 1

        row = {"time": ts}
        for c in currencies:
            row[c] = exposure.get(c, 0)
        records.append(row)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.set_index("time")

    return df
