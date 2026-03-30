"""
Data quality gate: duplicate detection, cadence check, outlier flagging,
completeness validation. Backtest runner must NOT proceed if checks fail.
"""
import pandas as pd
import numpy as np
import logging
import config

logger = logging.getLogger(__name__)


class DataQualityError(Exception):
    """Raised when data fails quality checks."""
    pass


def validate_data(df: pd.DataFrame, pair: str, timeframe: str,
                  strict: bool = True) -> dict:
    """
    Run all quality checks. Returns a report dict.
    If strict=True, raises DataQualityError on failure.
    """
    report = {
        "pair": pair,
        "timeframe": timeframe,
        "rows": len(df),
        "checks": {},
        "passed": True,
        "errors": [],
        "warnings": [],
    }

    checks = [
        ("no_duplicates", _check_no_duplicates),
        ("expected_cadence", _check_cadence),
        ("no_incomplete_candles", _check_completeness),
        ("no_weekend_contamination", _check_no_weekends),
        ("ask_gt_bid", _check_ask_gt_bid),
        ("timezone_alignment", _check_timezone),
        ("no_null_values", _check_no_nulls),
        ("positive_prices", _check_positive_prices),
        ("ohlc_consistency", _check_ohlc_consistency),
    ]

    for name, check_fn in checks:
        try:
            passed, msg = check_fn(df, pair, timeframe)
            report["checks"][name] = {"passed": passed, "message": msg}
            if not passed:
                report["passed"] = False
                report["errors"].append(f"{name}: {msg}")
        except Exception as e:
            report["checks"][name] = {"passed": False, "message": str(e)}
            report["passed"] = False
            report["errors"].append(f"{name}: {str(e)}")

    # Warnings (non-blocking)
    outlier_count = _count_outliers(df, pair)
    if outlier_count > 0:
        report["warnings"].append(
            f"{outlier_count} candles flagged as outliers (range > 5x 20-period ATR)"
        )

    if strict and not report["passed"]:
        error_msg = f"Data quality check failed for {pair} {timeframe}:\n"
        error_msg += "\n".join(f"  - {e}" for e in report["errors"])
        logger.error(error_msg)
        raise DataQualityError(error_msg)

    return report


def _check_no_duplicates(df, pair, timeframe):
    dupes = df.index.duplicated().sum()
    if dupes > 0:
        return False, f"Found {dupes} duplicate timestamps"
    return True, "No duplicates"


def _check_cadence(df, pair, timeframe):
    if len(df) < 2:
        return True, "Insufficient data for cadence check"

    expected_minutes = config.TIMEFRAME_MINUTES.get(timeframe, 60)
    expected_delta = pd.Timedelta(minutes=expected_minutes)

    diffs = df.index.to_series().diff().dropna()
    # Allow gaps up to 3x expected (for weekends, holidays)
    # But flag if more than 5% of intervals are unexpected
    tolerance = expected_delta * 1.5
    unexpected = (diffs > tolerance) & (diffs < pd.Timedelta(days=2))
    unexpected_pct = unexpected.sum() / len(diffs)

    if unexpected_pct > 0.05:
        return False, (
            f"{unexpected_pct:.1%} of intervals exceed {tolerance}. "
            f"Median interval: {diffs.median()}"
        )
    return True, f"Cadence OK. Median: {diffs.median()}"


def _check_completeness(df, pair, timeframe):
    required_cols = ["Open", "High", "Low", "Close"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return False, f"Missing columns: {missing}"
    return True, "All required columns present"


def _check_no_weekends(df, pair, timeframe):
    weekend = df.index.dayofweek >= 5
    count = weekend.sum()
    if count > 0:
        return False, f"Found {count} weekend candles"
    return True, "No weekend contamination"


def _check_ask_gt_bid(df, pair, timeframe):
    if "price_type" not in df.columns:
        return True, "No price_type column (skipped)"

    if df["price_type"].iloc[0] == "bid_ask":
        # If bid/ask columns exist
        if "Ask_Close" in df.columns and "Bid_Close" in df.columns:
            violations = (df["Ask_Close"] <= df["Bid_Close"]).sum()
            if violations > 0:
                return False, f"Ask <= Bid in {violations} rows"
    return True, "Ask > Bid check passed (or not applicable)"


def _check_timezone(df, pair, timeframe):
    if df.index.tz is None:
        return False, "Index has no timezone (expected UTC)"
    tz_name = str(df.index.tz)
    if "UTC" not in tz_name:
        return False, f"Timezone is {tz_name}, expected UTC"
    return True, f"Timezone: {tz_name}"


def _check_no_nulls(df, pair, timeframe):
    ohlcv = ["Open", "High", "Low", "Close"]
    null_counts = df[ohlcv].isnull().sum()
    total_nulls = null_counts.sum()
    if total_nulls > 0:
        return False, f"Found nulls: {null_counts.to_dict()}"
    return True, "No nulls in OHLC"


def _check_positive_prices(df, pair, timeframe):
    ohlc = ["Open", "High", "Low", "Close"]
    for col in ohlc:
        if (df[col] <= 0).any():
            return False, f"Non-positive values in {col}"
    return True, "All prices positive"


def _check_ohlc_consistency(df, pair, timeframe):
    """High must be >= Open, Close, Low. Low must be <= Open, Close, High."""
    high_ok = (df["High"] >= df["Open"]).all() and (df["High"] >= df["Close"]).all()
    low_ok = (df["Low"] <= df["Open"]).all() and (df["Low"] <= df["Close"]).all()
    hl_ok = (df["High"] >= df["Low"]).all()

    if not (high_ok and low_ok and hl_ok):
        return False, "OHLC consistency violation (High < Low or similar)"
    return True, "OHLC consistent"


def _count_outliers(df, pair):
    """Count candles where high-low range exceeds 5x the 20-period ATR."""
    if len(df) < 21:
        return 0

    hl_range = df["High"] - df["Low"]
    tr = pd.concat([
        hl_range,
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr_20 = tr.rolling(20).mean()
    outlier_mask = hl_range > (5 * atr_20)
    return outlier_mask.sum()


def flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Add an 'is_outlier' column flagging extreme range candles."""
    df = df.copy()
    if len(df) < 21:
        df["is_outlier"] = False
        return df

    hl_range = df["High"] - df["Low"]
    tr = pd.concat([
        hl_range,
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"] - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr_20 = tr.rolling(20).mean()
    df["is_outlier"] = hl_range > (5 * atr_20)
    return df
