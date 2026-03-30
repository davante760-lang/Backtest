"""
Data normalization: DST-aware session calendar, timezone handling,
weekend removal, canonical schema.
"""
import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
import config


# Session timezone zones
_LONDON_TZ = ZoneInfo("Europe/London")
_NY_TZ = ZoneInfo("America/New_York")
_TOKYO_TZ = ZoneInfo("Asia/Tokyo")
_SYDNEY_TZ = ZoneInfo("Australia/Sydney")
_UTC = ZoneInfo("UTC")


def get_session_boundaries(date: datetime) -> dict:
    """
    Get DST-aware session boundaries for a given date.
    Returns UTC start/end times for each session.

    Sessions (local times):
        Tokyo:  00:00 - 09:00 JST (no DST)
        Sydney: 07:00 - 16:00 AEST/AEDT
        London: 08:00 - 16:30 GMT/BST
        New York: 08:00 - 17:00 EST/EDT
    """
    d = date.date() if isinstance(date, datetime) else date

    # Tokyo session (no DST)
    tokyo_open = datetime(d.year, d.month, d.day, 0, 0, tzinfo=_TOKYO_TZ)
    tokyo_close = datetime(d.year, d.month, d.day, 9, 0, tzinfo=_TOKYO_TZ)

    # Sydney session
    sydney_open = datetime(d.year, d.month, d.day, 7, 0, tzinfo=_SYDNEY_TZ)
    sydney_close = datetime(d.year, d.month, d.day, 16, 0, tzinfo=_SYDNEY_TZ)

    # London session
    london_open = datetime(d.year, d.month, d.day, 8, 0, tzinfo=_LONDON_TZ)
    london_close = datetime(d.year, d.month, d.day, 16, 30, tzinfo=_LONDON_TZ)

    # New York session
    ny_open = datetime(d.year, d.month, d.day, 8, 0, tzinfo=_NY_TZ)
    ny_close = datetime(d.year, d.month, d.day, 17, 0, tzinfo=_NY_TZ)

    return {
        "tokyo": (tokyo_open.astimezone(_UTC), tokyo_close.astimezone(_UTC)),
        "sydney": (sydney_open.astimezone(_UTC), sydney_close.astimezone(_UTC)),
        "london": (london_open.astimezone(_UTC), london_close.astimezone(_UTC)),
        "new_york": (ny_open.astimezone(_UTC), ny_close.astimezone(_UTC)),
    }


def tag_session(timestamp: pd.Timestamp) -> str:
    """
    Determine which trading session(s) a candle falls in.
    Returns the primary active session. Priority: london_ny overlap > london > new_york > tokyo > sydney > off_hours
    """
    dt = timestamp.to_pydatetime().replace(tzinfo=_UTC)
    boundaries = get_session_boundaries(dt)

    london_open, london_close = boundaries["london"]
    ny_open, ny_close = boundaries["new_york"]
    tokyo_open, tokyo_close = boundaries["tokyo"]

    # London/NY overlap
    if london_open <= dt < london_close and ny_open <= dt < ny_close:
        return "london_ny"
    if london_open <= dt < london_close:
        return "london"
    if ny_open <= dt < ny_close:
        return "new_york"
    if tokyo_open <= dt < tokyo_close:
        return "tokyo"

    return "off_hours"


def tag_sessions_vectorized(timestamps: pd.DatetimeIndex) -> pd.Series:
    """Vectorized session tagging for a DatetimeIndex."""
    return pd.Series([tag_session(ts) for ts in timestamps], index=timestamps)


def is_rollover_window(timestamp: pd.Timestamp) -> bool:
    """Check if timestamp falls within the rollover window (5PM ET +/- 15 min)."""
    dt = timestamp.to_pydatetime().replace(tzinfo=_UTC)
    et_dt = dt.astimezone(_NY_TZ)
    rollover_start = et_dt.replace(
        hour=config.ROLLOVER_ET_HOUR, minute=0, second=0
    ) - timedelta(minutes=config.ROLLOVER_BUFFER_MINUTES)
    rollover_end = et_dt.replace(
        hour=config.ROLLOVER_ET_HOUR, minute=0, second=0
    ) + timedelta(minutes=config.ROLLOVER_BUFFER_MINUTES)
    return rollover_start <= et_dt <= rollover_end


def remove_weekends(df: pd.DataFrame) -> pd.DataFrame:
    """Remove Saturday and Sunday candles."""
    if df.empty:
        return df
    mask = df.index.dayofweek < 5  # Mon=0, Fri=4
    return df[mask].copy()


def flag_weekend_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Flag Friday close to Sunday/Monday open gaps."""
    df = df.copy()
    df["weekend_gap"] = False
    if len(df) < 2:
        return df

    time_diff = df.index.to_series().diff()
    # Gaps larger than expected (e.g., > 2 days = weekend)
    gap_mask = time_diff > pd.Timedelta(days=2)
    df.loc[gap_mask, "weekend_gap"] = True
    return df


def normalize_dataframe(df: pd.DataFrame, pair: str, timeframe: str,
                         source: str = "unknown",
                         price_type: str = "bid_ask") -> pd.DataFrame:
    """
    Apply canonical schema to raw OHLCV data.

    Expected input columns: Open, High, Low, Close, Volume
    (and optionally: Bid_Open, Bid_High, Bid_Low, Bid_Close,
     Ask_Open, Ask_High, Ask_Low, Ask_Close)

    Output columns:
        Open, High, Low, Close, Volume,
        source, price_type, pair, timeframe, session
    """
    df = df.copy()

    # Ensure UTC timezone
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    # Sort by time
    df = df.sort_index()

    # Remove weekends
    df = remove_weekends(df)

    # Flag weekend gaps
    df = flag_weekend_gaps(df)

    # Add metadata
    df["source"] = source
    df["price_type"] = price_type
    df["pair"] = pair
    df["timeframe"] = timeframe

    # Tag sessions
    df["session"] = tag_sessions_vectorized(df.index)

    # Tag rollover window
    df["is_rollover"] = pd.Series(
        [is_rollover_window(ts) for ts in df.index], index=df.index
    )

    return df


def generate_synthetic_data(pair: str, timeframe: str,
                            n_bars: int = None) -> pd.DataFrame:
    """
    Generate synthetic OHLCV data for development/testing ONLY.
    Hard-gated: raises if DEV_ONLY is False.
    """
    if not config.DEV_ONLY:
        raise RuntimeError(
            "Synthetic data generation is disabled. Set DEV_ONLY=True for testing."
        )

    if n_bars is None:
        n_bars = config.SYNTHETIC_BARS

    np.random.seed(42)

    ps = config.pip_size(pair)
    start_price = config.SYNTHETIC_START_PRICE
    if pair in config.JPY_PAIRS:
        start_price = 110.0

    freq_map = {"H1": "1h", "H4": "4h", "D1": "1D"}
    freq = freq_map.get(timeframe, "1h")

    dates = pd.date_range(
        start="2019-01-02", periods=n_bars, freq=freq, tz="UTC"
    )
    # Remove weekends
    dates = dates[dates.dayofweek < 5]
    dates = dates[:n_bars]

    returns = np.random.normal(0, config.SYNTHETIC_VOLATILITY, len(dates))
    close_prices = start_price * np.exp(np.cumsum(returns))

    spread = config.SYNTHETIC_SPREAD_PIPS * ps
    high_offset = np.abs(np.random.normal(0, config.SYNTHETIC_VOLATILITY * 0.5, len(dates)))
    low_offset = np.abs(np.random.normal(0, config.SYNTHETIC_VOLATILITY * 0.5, len(dates)))

    df = pd.DataFrame({
        "Open": close_prices * (1 + np.random.normal(0, 0.0001, len(dates))),
        "High": close_prices * (1 + high_offset),
        "Low": close_prices * (1 - low_offset),
        "Close": close_prices,
        "Volume": np.random.randint(100, 10000, len(dates)),
    }, index=dates)

    # Ensure OHLC consistency
    df["High"] = df[["Open", "High", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "Low", "Close"]].min(axis=1)

    return normalize_dataframe(df, pair, timeframe,
                               source="synthetic", price_type="mid")
