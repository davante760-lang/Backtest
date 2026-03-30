"""
Flash crash / gap stress test.
Simulates adverse gaps and calculates survivability.
"""
import pandas as pd
import numpy as np
import config


def flash_crash_test(trades: list, equity: float,
                      gap_pct: float = None) -> dict:
    """
    For each trade, simulate an adverse gap where price jumps past the stop.
    Calculate resulting loss assuming stop fills at gap price.

    Args:
        trades: List of trade dicts with entry_price, sl_price, direction, position_size
        equity: Account equity
        gap_pct: Gap size as fraction (default 5%)

    Returns:
        dict with worst-case loss, max single trade impact, survivability assessment
    """
    if gap_pct is None:
        gap_pct = config.FLASH_CRASH_GAP_PCT

    results = []
    max_loss_pct = 0
    catastrophic_trades = 0

    for trade in trades:
        entry = trade.get("entry_price", 0)
        sl = trade.get("sl_price", 0)
        direction = trade.get("direction", "long")
        pair = trade.get("pair", "EUR_USD")
        size = trade.get("position_size", config.MIN_LOT_SIZE)

        # Simulate adverse gap
        if direction == "long":
            gap_price = entry * (1 - gap_pct)
            # Stop fills at gap price, not SL price
            actual_exit = min(gap_price, sl)
            loss_price = entry - actual_exit
        else:
            gap_price = entry * (1 + gap_pct)
            actual_exit = max(gap_price, sl)
            loss_price = actual_exit - entry

        pip_loss = loss_price / config.pip_size(pair)
        usd_loss = pip_loss * config.pip_size(pair) * size
        loss_pct = usd_loss / equity if equity > 0 else 0

        if loss_pct > max_loss_pct:
            max_loss_pct = loss_pct

        if loss_pct > config.FLASH_CRASH_MAX_SINGLE_TRADE_LOSS:
            catastrophic_trades += 1

        results.append({
            "pair": pair,
            "direction": direction,
            "entry_price": entry,
            "sl_price": sl,
            "gap_price": gap_price,
            "actual_exit": actual_exit,
            "loss_pips": pip_loss,
            "loss_usd": usd_loss,
            "loss_pct_equity": loss_pct,
            "is_catastrophic": loss_pct > config.FLASH_CRASH_MAX_SINGLE_TRADE_LOSS,
        })

    return {
        "total_trades_tested": len(trades),
        "catastrophic_trades": catastrophic_trades,
        "max_single_trade_loss_pct": max_loss_pct,
        "passes_stress_test": catastrophic_trades == 0,
        "gap_pct_used": gap_pct,
        "trade_details": results,
        "recommendation": (
            "PASS" if catastrophic_trades == 0
            else f"FAIL: {catastrophic_trades} trades exceed "
                 f"{config.FLASH_CRASH_MAX_SINGLE_TRADE_LOSS:.0%} equity loss on "
                 f"{gap_pct:.0%} gap. Requires capital cap or discard."
        ),
    }


def gap_to_zero_test(trades: list, equity: float) -> dict:
    """
    Extreme scenario: what if price gaps to zero (or doubles for shorts)?
    This is the absolute worst case (e.g., currency peg break).
    """
    max_loss = 0
    for trade in trades:
        entry = trade.get("entry_price", 0)
        direction = trade.get("direction", "long")
        pair = trade.get("pair", "EUR_USD")
        size = trade.get("position_size", config.MIN_LOT_SIZE)

        if direction == "long":
            # Price goes to zero
            loss = entry * size
        else:
            # Price doubles
            loss = entry * size

        loss_pct = loss / equity if equity > 0 else float("inf")
        if loss_pct > max_loss:
            max_loss = loss_pct

    return {
        "max_total_loss_pct": max_loss,
        "would_blow_up_account": max_loss > 1.0,
    }
