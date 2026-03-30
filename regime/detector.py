"""
Regime detection: ADX trend/range, ATR volatility buckets, session tagger.
All regime features use the LAST CLOSED D1 bar only (anti-lookahead).
"""
import pandas as pd
import numpy as np
import config
from data.normalizer import tag_sessions_vectorized


def calculate_adx(df: pd.DataFrame, period: int = None) -> pd.Series:
    """Calculate Average Directional Index (ADX)."""
    if period is None:
        period = config.REGIME_ADX_PERIOD

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, min_periods=period).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr)

    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di))
    adx = dx.ewm(alpha=1/period, min_periods=period).mean()

    return adx


def calculate_atr(df: pd.DataFrame, period: int = None) -> pd.Series:
    """Calculate Average True Range."""
    if period is None:
        period = config.REGIME_ATR_PERIOD

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    return tr.rolling(period).mean()


def detect_trend_regime(adx_value: float) -> str:
    """Classify trend regime from ADX value."""
    if adx_value >= config.REGIME_ADX_TRENDING:
        return "trending"
    elif adx_value <= config.REGIME_ADX_RANGING:
        return "ranging"
    else:
        return "transitional"


def detect_vol_regime(current_atr: float, atr_sma: float) -> str:
    """Classify volatility regime from ATR relative to its SMA."""
    if atr_sma == 0 or pd.isna(atr_sma):
        return "normal"

    ratio = current_atr / atr_sma
    if ratio >= config.REGIME_HIGH_VOL_MULT:
        return "high_vol"
    elif ratio <= config.REGIME_LOW_VOL_MULT:
        return "low_vol"
    else:
        return "normal_vol"


def build_regime_series(d1_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build regime classification from D1 data.
    Returns DataFrame with columns: trend_regime, vol_regime, regime_bucket
    """
    adx = calculate_adx(d1_df)
    atr = calculate_atr(d1_df)
    atr_sma = atr.rolling(config.REGIME_ATR_SMA_PERIOD).mean()

    trend_regimes = adx.apply(detect_trend_regime)
    vol_regimes = pd.Series(
        [detect_vol_regime(a, s) for a, s in zip(atr, atr_sma)],
        index=d1_df.index
    )

    regime_df = pd.DataFrame({
        "adx": adx,
        "atr": atr,
        "atr_sma": atr_sma,
        "trend_regime": trend_regimes,
        "vol_regime": vol_regimes,
    }, index=d1_df.index)

    # Combined regime bucket (4 categories)
    regime_df["regime_bucket"] = regime_df.apply(
        lambda r: _bucket(r["trend_regime"], r["vol_regime"]), axis=1
    )

    return regime_df


def _bucket(trend: str, vol: str) -> str:
    """Map trend+vol to one of 4 simple buckets."""
    if trend == "trending":
        if vol == "high_vol":
            return "trending_highvol"
        else:
            return "trending_normalvol"
    else:  # ranging or transitional
        if vol == "high_vol":
            return "ranging_highvol"
        else:
            return "ranging_normalvol"


def merge_regime_to_intraday(intraday_df: pd.DataFrame,
                               regime_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge D1 regime data to H1/H4 data.
    ANTI-LOOKAHEAD: Uses the LAST CLOSED D1 bar only.
    Each intraday bar gets the regime from the previous D1 close.
    """
    intraday = intraday_df.copy()

    # Shift regime by 1 to ensure we only use completed D1 bars
    regime_shifted = regime_df.shift(1)

    # Reindex to intraday frequency using forward fill
    regime_cols = ["trend_regime", "vol_regime", "regime_bucket", "adx", "atr"]
    available_cols = [c for c in regime_cols if c in regime_shifted.columns]

    for col in available_cols:
        intraday[f"d1_{col}"] = regime_shifted[col].reindex(
            intraday.index, method="ffill"
        )

    return intraday


def tag_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Add session tags to DataFrame."""
    df = df.copy()
    if "session" not in df.columns:
        df["session"] = tag_sessions_vectorized(df.index)
    return df
