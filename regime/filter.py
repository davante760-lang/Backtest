"""
Regime filter: enforce regime maps and minimum trade counts per bucket.
"""
import pandas as pd
import numpy as np
import config


class RegimeFilter:
    """Filter trades by regime and build allowed regime maps."""

    def __init__(self):
        self.min_trades_per_bucket = config.REGIME_MIN_TRADES_PER_BUCKET

    def build_regime_map(self, trades: list) -> dict:
        """
        Build an allowed regime map from OOS trade results.
        Only include regime buckets with sufficient trades AND positive expectancy.

        Args:
            trades: List of trade dicts with 'regime_bucket' and 'pnl' keys

        Returns:
            dict mapping regime_bucket -> {allowed: bool, trades: int, expectancy: float}
        """
        if not trades:
            return {}

        df = pd.DataFrame(trades)
        if "regime_bucket" not in df.columns:
            return {}

        regime_map = {}
        for bucket, group in df.groupby("regime_bucket"):
            n_trades = len(group)
            expectancy = group["pnl"].mean() if "pnl" in group.columns else 0

            allowed = (
                n_trades >= self.min_trades_per_bucket
                and expectancy > 0
            )

            regime_map[bucket] = {
                "allowed": allowed,
                "trades": n_trades,
                "expectancy": expectancy,
                "win_rate": (group["pnl"] > 0).mean() if "pnl" in group.columns else 0,
            }

        return regime_map

    def is_entry_allowed(self, regime_bucket: str, regime_map: dict) -> bool:
        """Check if entry is allowed in the current regime."""
        if not regime_map:
            return True  # no regime map = allow all

        bucket_info = regime_map.get(regime_bucket)
        if bucket_info is None:
            return False  # unknown regime = deny

        return bucket_info.get("allowed", False)

    def segment_performance(self, trades: list) -> pd.DataFrame:
        """
        Break out performance by regime bucket.
        Returns DataFrame with metrics per bucket.
        """
        if not trades:
            return pd.DataFrame()

        df = pd.DataFrame(trades)
        if "regime_bucket" not in df.columns or "pnl" not in df.columns:
            return pd.DataFrame()

        segments = []
        for bucket, group in df.groupby("regime_bucket"):
            pnl = group["pnl"]
            wins = pnl[pnl > 0]
            losses = pnl[pnl <= 0]

            # Sortino calculation
            negative_returns = pnl[pnl < 0]
            downside_std = negative_returns.std() if len(negative_returns) > 1 else 1e-10
            sortino = (pnl.mean() / downside_std) if downside_std > 0 else 0

            segments.append({
                "regime_bucket": bucket,
                "trades": len(group),
                "expectancy": pnl.mean(),
                "total_pnl": pnl.sum(),
                "win_rate": (pnl > 0).mean(),
                "avg_win": wins.mean() if len(wins) > 0 else 0,
                "avg_loss": losses.mean() if len(losses) > 0 else 0,
                "sortino": sortino,
                "profit_factor": (
                    abs(wins.sum() / losses.sum())
                    if len(losses) > 0 and losses.sum() != 0
                    else float("inf") if len(wins) > 0
                    else 0
                ),
            })

        return pd.DataFrame(segments)
