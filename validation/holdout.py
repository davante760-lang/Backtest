"""
Holdout validation: final 20% of data, locked until config is frozen.
Checksum verification ensures no post-hoc changes.
"""
import pandas as pd
import numpy as np
import logging
import config
from hypothesis_registry import HypothesisRegistry

logger = logging.getLogger(__name__)


class HoldoutValidator:
    """
    Manages the final holdout data split.
    Data is COMPLETELY UNTOUCHED until strategy definitions, parameter grids,
    ranking rules, and portfolio rules are frozen.
    """

    def __init__(self, config_hash: str = None):
        self.config_hash = config_hash
        self.registry = HypothesisRegistry()
        self._unlocked = False

    def split_data(self, data: dict) -> tuple:
        """
        Split data into development and holdout sets.
        Returns: (dev_data, holdout_data)

        The holdout portion is the most recent HOLDOUT_FRACTION of each dataset.
        """
        dev_data = {}
        holdout_data = {}

        for key, df in data.items():
            n = len(df)
            split_idx = int(n * (1 - config.HOLDOUT_FRACTION))

            dev_data[key] = df.iloc[:split_idx].copy()
            holdout_data[key] = df.iloc[split_idx:].copy()

            pair = key[0] if isinstance(key, tuple) else key
            tf = key[1] if isinstance(key, tuple) else "unknown"
            logger.info(
                f"Holdout split {pair} {tf}: "
                f"dev={split_idx} bars, holdout={n - split_idx} bars"
            )

        return dev_data, holdout_data

    def unlock_holdout(self, config_hash: str) -> bool:
        """
        Unlock holdout data for evaluation.
        Requires config hash to match the pre-registered hypothesis.
        """
        if not self.registry.verify_config(config_hash):
            logger.error(
                "Config hash mismatch! The hypothesis config has been modified "
                "since registration. Holdout cannot be unlocked."
            )
            return False

        self._unlocked = True
        logger.info("Holdout unlocked. Config hash verified.")
        return True

    def evaluate_holdout(self, strategy_class, holdout_data: pd.DataFrame,
                          params: dict, pair: str, timeframe: str,
                          is_custom: bool = False,
                          all_pair_data: dict = None) -> dict:
        """
        Evaluate a strategy on holdout data.
        Only works if holdout has been unlocked.
        """
        if not self._unlocked:
            raise RuntimeError(
                "Holdout is locked. Call unlock_holdout() with verified config hash first."
            )

        from validation.walk_forward import WalkForwardEngine
        engine = WalkForwardEngine()

        result = engine._evaluate(
            strategy_class, holdout_data, params, pair,
            is_custom, all_pair_data
        )

        if result is None:
            return {"passed": False, "reason": "evaluation_failed", "metrics": {}}

        metrics = result.get("metrics", {})
        trades = result.get("trades", [])

        # Check holdout criteria
        max_dd = abs(metrics.get("max_drawdown", 1.0))
        passed = max_dd < config.HOLDOUT_MAX_DRAWDOWN

        return {
            "passed": passed,
            "max_drawdown": max_dd,
            "threshold": config.HOLDOUT_MAX_DRAWDOWN,
            "total_trades": len(trades),
            "metrics": metrics,
            "trades": trades,
            "reason": "pass" if passed else f"drawdown {max_dd:.1%} > {config.HOLDOUT_MAX_DRAWDOWN:.0%}",
        }
