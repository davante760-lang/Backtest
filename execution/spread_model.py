"""
Spread model: per-pair, per-session spread from bid/ask data or fallback schedule.
Handles rollover window and high-impact news buffers.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import logging
import config
from data.normalizer import tag_session, is_rollover_window

logger = logging.getLogger(__name__)


class SpreadModel:
    """Calculate realistic spread costs per trade."""

    def __init__(self, news_calendar_path: str = None):
        self.news_events = self._load_news_calendar(
            news_calendar_path or config.NEWS_CALENDAR_PATH
        )

    def _load_news_calendar(self, path: str) -> pd.DataFrame:
        p = Path(path)
        if p.exists():
            df = pd.read_csv(p)
            df["datetime"] = pd.to_datetime(
                df["date"] + " " + df["time_utc"]
            ).dt.tz_localize("UTC")
            return df
        logger.warning(f"News calendar not found at {path}")
        return pd.DataFrame()

    def get_spread_pips(self, pair: str, timestamp: pd.Timestamp,
                         df: pd.DataFrame = None) -> float:
        """
        Get spread in pips for a given pair and timestamp.

        Priority:
        1. Historical bid/ask spread from data (if available)
        2. Fallback schedule based on pair class and session
        3. Multipliers for rollover window and news events
        """
        spread = self._base_spread(pair, timestamp, df)

        # Rollover window: 2x spread
        if is_rollover_window(timestamp):
            spread *= config.ROLLOVER_SPREAD_MULTIPLIER

        # News buffer: no entries (return very high spread to block)
        if self._is_news_window(timestamp, pair):
            spread = 999.0  # effectively blocks entry

        return spread

    def _base_spread(self, pair: str, timestamp: pd.Timestamp,
                      df: pd.DataFrame = None) -> float:
        """Get base spread from data or fallback."""
        # Try historical bid/ask
        if df is not None and "Ask_Close" in df.columns and "Bid_Close" in df.columns:
            idx = df.index.get_indexer([timestamp], method="nearest")[0]
            if 0 <= idx < len(df):
                ask = df.iloc[idx]["Ask_Close"]
                bid = df.iloc[idx]["Bid_Close"]
                spread_price = ask - bid
                ps = config.pip_size(pair)
                if ps > 0:
                    return spread_price / ps

        # Fallback to schedule
        return self._fallback_spread(pair, timestamp)

    def _fallback_spread(self, pair: str, timestamp: pd.Timestamp) -> float:
        """Get fallback spread based on pair class and session."""
        pair_class = config.get_pair_class(pair)
        session = tag_session(timestamp)

        # Map session to spread category
        if session in ("london", "new_york", "london_ny"):
            session_key = "london_ny"
        else:
            session_key = "asian_offhours"

        return config.SPREAD_FALLBACK.get(pair_class, {}).get(session_key, 3.0)

    def _is_news_window(self, timestamp: pd.Timestamp, pair: str) -> bool:
        """Check if timestamp falls within news buffer window."""
        if self.news_events.empty:
            return False

        buffer = timedelta(minutes=config.NEWS_BUFFER_MINUTES)

        # Check relevant currency
        base, quote = pair.split("_")

        for _, event in self.news_events.iterrows():
            event_currency = event.get("currency", "")
            if event_currency not in (base, quote):
                continue

            event_time = event["datetime"]
            if abs((timestamp - event_time).total_seconds()) <= buffer.total_seconds():
                return True

        return False

    def apply_spread_to_entry(self, entry_price: float, direction: str,
                               spread_pips: float, pair: str) -> float:
        """
        Adjust entry price for spread.
        Long: buy at ask (price + half spread)
        Short: sell at bid (price - half spread)
        """
        half_spread = spread_pips * config.pip_size(pair) / 2

        if direction == "long":
            return entry_price + half_spread
        else:
            return entry_price - half_spread

    def calculate_spread_cost_pips(self, pair: str, entry_time: pd.Timestamp,
                                    df: pd.DataFrame = None) -> float:
        """Get full round-trip spread cost in pips."""
        return self.get_spread_pips(pair, entry_time, df)
