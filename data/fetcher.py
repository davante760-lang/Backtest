"""
Data fetcher: OANDA v3 REST API + Parquet caching with metadata.
Fallback: synthetic data for DEV_ONLY mode.
"""
import os
import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import pandas as pd
import numpy as np
import config
from data.normalizer import normalize_dataframe, generate_synthetic_data
from data.validator import validate_data, DataQualityError

logger = logging.getLogger(__name__)


class OANDAFetcher:
    """Fetch candle data from OANDA v3 REST API."""

    MAX_CANDLES_PER_REQUEST = 5000

    def __init__(self, api_key: str = None, account_id: str = None):
        self.api_key = api_key or config.OANDA_API_KEY
        self.account_id = account_id or config.OANDA_ACCOUNT_ID
        self.base_url = config.OANDA_BASE_URL

    def _request(self, endpoint: str, params: dict = None) -> dict:
        url = f"{self.base_url}/{config.OANDA_API_VERSION}/{endpoint}"
        if params:
            query = "&".join(f"{k}={v}" for k, v in params.items())
            url = f"{url}?{query}"

        req = Request(url)
        req.add_header("Authorization", f"Bearer {self.api_key}")
        req.add_header("Content-Type", "application/json")

        try:
            with urlopen(req) as resp:
                return json.loads(resp.read().decode())
        except HTTPError as e:
            logger.error(f"OANDA API error: {e.code} - {e.read().decode()}")
            raise
        except URLError as e:
            logger.error(f"Network error: {e.reason}")
            raise

    def fetch_candles(self, pair: str, timeframe: str,
                      from_time: str = None, to_time: str = None,
                      count: int = None) -> pd.DataFrame:
        """
        Fetch BA (bid/ask) candles from OANDA.
        Uses the 'complete' field to reject incomplete candles.
        """
        granularity = config.OANDA_GRANULARITY.get(timeframe, timeframe)

        params = {
            "granularity": granularity,
            "price": "BA",  # bid/ask, not midpoint
        }

        if from_time:
            params["from"] = from_time
        if to_time:
            params["to"] = to_time
        if count:
            params["count"] = min(count, self.MAX_CANDLES_PER_REQUEST)

        data = self._request(f"instruments/{pair}/candles", params)
        candles = data.get("candles", [])

        # Only keep complete candles
        candles = [c for c in candles if c.get("complete", False)]

        if not candles:
            return pd.DataFrame()

        records = []
        for c in candles:
            bid = c.get("bid", {})
            ask = c.get("ask", {})
            mid_o = (float(bid.get("o", 0)) + float(ask.get("o", 0))) / 2
            mid_h = (float(bid.get("h", 0)) + float(ask.get("h", 0))) / 2
            mid_l = (float(bid.get("l", 0)) + float(ask.get("l", 0))) / 2
            mid_c = (float(bid.get("c", 0)) + float(ask.get("c", 0))) / 2

            records.append({
                "time": c["time"],
                "Open": mid_o,
                "High": mid_h,
                "Low": mid_l,
                "Close": mid_c,
                "Volume": c.get("volume", 0),
                "Bid_Open": float(bid.get("o", 0)),
                "Bid_High": float(bid.get("h", 0)),
                "Bid_Low": float(bid.get("l", 0)),
                "Bid_Close": float(bid.get("c", 0)),
                "Ask_Open": float(ask.get("o", 0)),
                "Ask_High": float(ask.get("h", 0)),
                "Ask_Low": float(ask.get("l", 0)),
                "Ask_Close": float(ask.get("c", 0)),
            })

        df = pd.DataFrame(records)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")
        df.index = df.index.tz_convert("UTC")

        return df

    def fetch_full_history(self, pair: str, timeframe: str,
                           years: int = None) -> pd.DataFrame:
        """
        Fetch full history by paginating through OANDA API.
        """
        if years is None:
            years = config.IDEAL_HISTORY_YEARS

        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=years * 365)

        all_dfs = []
        current_from = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_str = end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        logger.info(f"Fetching {pair} {timeframe} from {current_from} to {end_str}")

        page = 0
        while True:
            page += 1
            try:
                df = self.fetch_candles(
                    pair, timeframe,
                    from_time=current_from,
                    count=self.MAX_CANDLES_PER_REQUEST
                )
            except Exception as e:
                logger.error(f"Failed to fetch {pair} {timeframe} page {page}: {e}")
                # Retry once after longer pause
                time.sleep(2)
                try:
                    df = self.fetch_candles(
                        pair, timeframe,
                        from_time=current_from,
                        count=self.MAX_CANDLES_PER_REQUEST
                    )
                except Exception as e2:
                    logger.error(f"Retry failed: {e2}")
                    break

            if df.empty:
                break

            all_dfs.append(df)
            total_bars = sum(len(d) for d in all_dfs)
            last_time = df.index[-1]
            logger.info(f"  {pair} {timeframe} page {page}: +{len(df)} bars (total: {total_bars}, through {last_time.date()})")

            if last_time >= pd.Timestamp(end_str, tz="UTC"):
                break

            # If we got very few bars, we're near the end of available data
            if len(df) < 10:
                logger.info(f"  {pair} {timeframe}: near end of data, stopping fetch")
                break

            # Move forward
            current_from = (last_time + timedelta(seconds=1)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )

            # Rate limiting — OANDA allows ~20 req/sec, 0.1s is safe
            time.sleep(0.1)

        if not all_dfs:
            return pd.DataFrame()

        result = pd.concat(all_dfs)
        result = result[~result.index.duplicated(keep="first")]
        result = result.sort_index()

        return result


class DataManager:
    """Manages data fetching, caching, validation, and normalization."""

    def __init__(self):
        self.cache_dir = Path(config.DATA_CACHE_DIR)
        self.cache_dir.mkdir(exist_ok=True)
        self.fetcher = OANDAFetcher()

    def _cache_path(self, pair: str, timeframe: str, source: str) -> Path:
        return self.cache_dir / f"{pair}_{timeframe}_{source}.parquet"

    def _load_cache(self, pair: str, timeframe: str,
                    source: str = "oanda") -> pd.DataFrame:
        path = self._cache_path(pair, timeframe, source)
        if path.exists():
            logger.info(f"Loading cached data: {path}")
            df = pd.read_parquet(path)
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            return df
        return pd.DataFrame()

    def _save_cache(self, df: pd.DataFrame, pair: str, timeframe: str,
                    source: str = "oanda"):
        path = self._cache_path(pair, timeframe, source)
        df["fetch_date"] = datetime.utcnow().isoformat()
        df.to_parquet(path)
        logger.info(f"Cached {len(df)} rows to {path}")

    def get_data(self, pair: str, timeframe: str,
                 use_cache: bool = True,
                 validate: bool = True) -> pd.DataFrame:
        """
        Get normalized, validated data for a pair/timeframe.
        Uses cache if available, otherwise fetches from OANDA.
        Falls back to synthetic data if DEV_ONLY=True and no real data.
        """
        source = "oanda"

        # Try cache first
        if use_cache:
            df = self._load_cache(pair, timeframe, source)
            if not df.empty:
                if validate:
                    try:
                        validate_data(df, pair, timeframe, strict=True)
                    except DataQualityError:
                        logger.warning(
                            f"Cached data for {pair} {timeframe} failed validation. "
                            "Re-fetching..."
                        )
                        df = pd.DataFrame()
                    else:
                        return df

        # Try OANDA API
        if config.OANDA_API_KEY:
            try:
                raw = self.fetcher.fetch_full_history(pair, timeframe)
                if not raw.empty:
                    df = normalize_dataframe(
                        raw, pair, timeframe,
                        source="oanda", price_type="bid_ask"
                    )
                    if validate:
                        validate_data(df, pair, timeframe, strict=True)
                    self._save_cache(df, pair, timeframe, source)
                    return df
            except Exception as e:
                logger.error(f"OANDA fetch failed for {pair} {timeframe}: {e}")

        # Fallback: synthetic data (DEV_ONLY)
        if config.DEV_ONLY:
            logger.warning(
                f"Using synthetic data for {pair} {timeframe} (DEV_ONLY=True)"
            )
            df = generate_synthetic_data(pair, timeframe)
            if validate:
                validate_data(df, pair, timeframe, strict=False)
            return df

        raise DataQualityError(
            f"No data available for {pair} {timeframe} and DEV_ONLY is False. "
            "Configure OANDA API credentials or enable DEV_ONLY."
        )

    def get_all_data(self, pairs: list = None, timeframes: list = None,
                     validate: bool = True) -> dict:
        """
        Fetch data for all pair/timeframe combinations.
        Returns: {(pair, timeframe): DataFrame}
        """
        if pairs is None:
            pairs = config.ALL_PAIRS
        if timeframes is None:
            timeframes = config.ALL_TIMEFRAMES

        data = {}
        total = len(pairs) * len(timeframes)
        count = 0

        for pair in pairs:
            for tf in timeframes:
                count += 1
                logger.info(f"[{count}/{total}] Loading {pair} {tf}...")
                try:
                    df = self.get_data(pair, tf, validate=validate)
                    data[(pair, tf)] = df
                    logger.info(f"  -> {len(df)} bars loaded")
                except Exception as e:
                    logger.error(f"  -> FAILED: {e}")
                    if not config.DEV_ONLY:
                        raise

        return data
