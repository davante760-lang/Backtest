"""
Swap/rollover cost model. Apply daily financing to positions held past 5 PM ET.
Handle triple-swap days (typically Wednesday).
"""
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
import config

_NY_TZ = ZoneInfo("America/New_York")


# Static swap rates (annualized, in pips per lot per day)
# Positive = you receive, Negative = you pay
# These are conservative estimates; real rates change with central bank policy
SWAP_RATES = {
    # pair: (long_swap_pips_per_day, short_swap_pips_per_day)
    "EUR_USD": (-0.8, 0.3),
    "GBP_USD": (-0.6, 0.1),
    "USD_JPY": (0.5, -0.9),
    "USD_CHF": (0.4, -0.7),
    "AUD_USD": (-0.3, -0.1),
    "USD_CAD": (0.2, -0.5),
    "NZD_USD": (-0.2, -0.2),
    "EUR_GBP": (-0.5, 0.1),
    "EUR_AUD": (-1.0, 0.4),
    "EUR_CAD": (-0.7, 0.2),
    "EUR_NZD": (-0.9, 0.3),
    "GBP_JPY": (0.4, -1.0),
    "GBP_AUD": (-0.5, 0.0),
    "GBP_CAD": (-0.3, -0.1),
    "AUD_NZD": (0.1, -0.4),
    "AUD_JPY": (0.3, -0.7),
    "CAD_JPY": (0.4, -0.8),
    "NZD_JPY": (0.2, -0.6),
}


class SwapModel:
    """Calculate rollover/swap costs for held positions."""

    def __init__(self, swap_rates: dict = None):
        self.swap_rates = swap_rates or SWAP_RATES

    def get_daily_swap_pips(self, pair: str, direction: str) -> float:
        """
        Get daily swap cost/credit in pips.

        Args:
            pair: Currency pair
            direction: 'long' or 'short'

        Returns:
            Swap in pips (negative = cost, positive = credit)
        """
        rates = self.swap_rates.get(pair, (-0.5, -0.5))  # conservative default

        if direction == "long":
            return rates[0]
        else:
            return rates[1]

    def calculate_swap_cost(self, pair: str, direction: str,
                             entry_time: pd.Timestamp,
                             exit_time: pd.Timestamp,
                             position_size: int = 100_000) -> dict:
        """
        Calculate total swap cost for a trade.

        Returns dict with:
            - total_swap_pips: total swap in pips
            - total_swap_usd: approximate USD value
            - nights_held: number of overnight rollovers
            - triple_swap_days: number of triple-swap days hit
        """
        daily_swap = self.get_daily_swap_pips(pair, direction)

        # Count rollover nights (5 PM ET crossings)
        nights = 0
        triple_days = 0

        current = entry_time.to_pydatetime()
        if current.tzinfo is None:
            current = current.replace(tzinfo=ZoneInfo("UTC"))
        end = exit_time.to_pydatetime()
        if end.tzinfo is None:
            end = end.replace(tzinfo=ZoneInfo("UTC"))

        check = current
        while check < end:
            et_time = check.astimezone(_NY_TZ)
            # Check if we cross 5 PM ET
            rollover_time = et_time.replace(
                hour=config.ROLLOVER_ET_HOUR, minute=0, second=0, microsecond=0
            )

            next_check = check + pd.Timedelta(hours=1)

            if check <= rollover_time.astimezone(ZoneInfo("UTC")) < next_check:
                # Wednesday = triple swap day (most brokers)
                if et_time.weekday() == 2:  # Wednesday
                    nights += 3
                    triple_days += 1
                else:
                    nights += 1

            check = next_check

        total_pips = daily_swap * nights
        pip_val = config.pip_size(pair) * position_size
        total_usd = total_pips * pip_val

        return {
            "total_swap_pips": total_pips,
            "total_swap_usd": total_usd,
            "nights_held": nights,
            "triple_swap_days": triple_days,
            "daily_swap_pips": daily_swap,
        }

    def get_carry_rankings(self) -> pd.DataFrame:
        """
        Rank pairs by swap rate differential for carry strategy.
        Returns DataFrame sorted by net carry (long_swap - short_swap).
        """
        records = []
        for pair, (long_swap, short_swap) in self.swap_rates.items():
            records.append({
                "pair": pair,
                "long_swap": long_swap,
                "short_swap": short_swap,
                "net_carry_long": long_swap,
                "net_carry_short": -short_swap,  # if shorting, you receive the short swap
            })

        df = pd.DataFrame(records)
        df = df.sort_values("net_carry_long", ascending=False)
        return df
