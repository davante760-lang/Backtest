"""
Position sizing: pip value calculation, volatility-adjusted sizing, lot rounding.
"""
import math
import numpy as np
import config


def pip_value_in_account_currency(pair: str, current_price: float,
                                   lot_size: int = 100_000) -> float:
    """
    Calculate the value of 1 pip in account currency (USD) for a given pair.

    For pairs where USD is the quote currency (EUR/USD, GBP/USD, etc.):
        1 pip = pip_size * lot_size (already in USD)

    For pairs where USD is the base currency (USD/JPY, USD/CHF, etc.):
        1 pip = pip_size * lot_size / current_price

    For cross pairs (EUR/GBP, etc.):
        Need quote currency to USD conversion. Simplified: use current_price
        of the quote/USD pair. For now, approximate with 1.0 if unknown.
    """
    ps = config.pip_size(pair)
    base, quote = pair.split("_")

    if quote == config.ACCOUNT_CURRENCY:
        return ps * lot_size
    elif base == config.ACCOUNT_CURRENCY:
        if current_price == 0:
            return 0.0
        return ps * lot_size / current_price
    else:
        # Cross pair: pip value = pip_size * lot_size / quote_to_account_rate
        # For simplicity, we'd need the quote/USD rate. Return approximate.
        # In production, fetch the live quote/USD rate.
        return ps * lot_size  # conservative approximation


def calculate_position_size(
    equity: float,
    risk_pct: float,
    stop_loss_pips: float,
    pair: str,
    current_price: float,
    current_atr: float = None,
    avg_atr: float = None,
) -> int:
    """
    Calculate position size in units.

    Args:
        equity: Current account equity in USD
        risk_pct: Fraction of equity to risk (e.g., 0.005 for 0.5%)
        stop_loss_pips: Stop loss distance in pips
        pair: Currency pair
        current_price: Current price of the pair
        current_atr: Current ATR (for vol adjustment)
        avg_atr: Average ATR over lookback (for vol adjustment)

    Returns:
        Position size in units, floored to nearest 1,000
    """
    if stop_loss_pips <= 0:
        return 0

    risk_amount = equity * risk_pct
    pip_val = pip_value_in_account_currency(pair, current_price, lot_size=1)

    if pip_val <= 0:
        return 0

    raw_units = risk_amount / (stop_loss_pips * pip_val)

    # Volatility adjustment: scale inversely with ATR relative to average
    if current_atr is not None and avg_atr is not None and avg_atr > 0:
        vol_ratio = current_atr / avg_atr
        if vol_ratio > 0:
            raw_units /= vol_ratio

    # Floor to nearest lot rounding
    units = int(math.floor(raw_units / config.LOT_ROUNDING) * config.LOT_ROUNDING)

    # Enforce minimum
    if units < config.MIN_LOT_SIZE:
        return 0  # Can't meet minimum lot size

    return units


def pips_to_price(pips: float, pair: str) -> float:
    """Convert pip distance to price distance."""
    return pips * config.pip_size(pair)


def price_to_pips(price_distance: float, pair: str) -> float:
    """Convert price distance to pips."""
    ps = config.pip_size(pair)
    if ps == 0:
        return 0.0
    return price_distance / ps
