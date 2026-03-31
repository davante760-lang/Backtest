"""
Rolling Walk-Forward Analysis with nested parameter optimization.
Train window -> optimize params -> test on OOS window -> roll forward.
"""
import pandas as pd
import numpy as np
from datetime import timedelta
from itertools import product
import logging
import config
from backtesting import Backtest

logger = logging.getLogger(__name__)


class WalkForwardEngine:
    """
    Rolling walk-forward analysis engine.
    Handles both backtesting.py strategies and custom strategies.
    """

    def __init__(self):
        self.results = []

    def run_walk_forward(self, strategy_class, data: pd.DataFrame,
                          param_grid: dict, pair: str, timeframe: str,
                          is_custom: bool = False,
                          all_pair_data: dict = None) -> dict:
        """
        Run rolling walk-forward with nested parameter optimization.

        Args:
            strategy_class: Strategy class to test
            data: DataFrame with OHLCV data
            param_grid: Dict of parameter grids to optimize
            pair: Currency pair
            timeframe: Timeframe
            is_custom: True for custom strategies (carry, momentum)
            all_pair_data: Dict of all pair data (for custom strategies)

        Returns:
            dict with IS/OOS results per fold and aggregate metrics
        """
        train_months = config.WF_TRAIN_MONTHS.get(timeframe, 12)
        test_months = config.WF_TEST_MONTHS.get(timeframe, 3)

        if len(data) < 100:
            logger.warning(f"Insufficient data for walk-forward: {len(data)} bars")
            return self._empty_result()

        # Generate fold boundaries
        folds = self._generate_folds(data, train_months, test_months)

        if not folds:
            logger.warning("No valid folds generated")
            return self._empty_result()

        logger.info(f"Walk-forward: {len(folds)} folds for {pair} {timeframe}")

        # Generate parameter combinations
        param_combos = self._generate_param_combos(param_grid)
        total_trials = len(param_combos) * len(folds)
        logger.info(f"Total parameter combos: {len(param_combos)}, total trials: {total_trials}")

        all_oos_trades = []
        all_is_trades = []
        fold_results = []
        param_stability = []

        for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(folds):
            logger.info(f"  Fold {fold_idx + 1}/{len(folds)}: "
                        f"Train {train_start.date()}-{train_end.date()}, "
                        f"Test {test_start.date()}-{test_end.date()}")

            train_data = data[train_start:train_end]
            test_data = data[test_start:test_end]

            if len(train_data) < 50 or len(test_data) < 10:
                logger.warning(f"  Skipping fold {fold_idx + 1}: insufficient data")
                continue

            # Inner loop: optimize on train
            best_params, best_is_sharpe, is_results = self._optimize_params(
                strategy_class, train_data, param_combos, pair, is_custom, all_pair_data
            )

            if best_params is None:
                continue

            param_stability.append(best_params.copy())

            # Outer loop: evaluate on test with best params
            oos_result = self._evaluate(
                strategy_class, test_data, best_params, pair, is_custom, all_pair_data
            )

            if oos_result is None:
                continue

            oos_trades = oos_result.get("trades", [])
            is_trades = is_results.get("trades", [])

            # Tag trades with fold info
            for t in oos_trades:
                t["fold"] = fold_idx
                t["fold_type"] = "oos"
                t["pair"] = pair
                t["timeframe"] = timeframe
            for t in is_trades:
                t["fold"] = fold_idx
                t["fold_type"] = "is"

            all_oos_trades.extend(oos_trades)
            all_is_trades.extend(is_trades)

            fold_results.append({
                "fold": fold_idx,
                "train_period": (str(train_start), str(train_end)),
                "test_period": (str(test_start), str(test_end)),
                "best_params": best_params,
                "is_sharpe": best_is_sharpe,
                "oos_trades": len(oos_trades),
                "oos_metrics": oos_result.get("metrics", {}),
                "is_metrics": is_results.get("metrics", {}),
            })

        # Aggregate results
        aggregate = self._aggregate_results(all_oos_trades, all_is_trades, fold_results)
        aggregate["total_trials"] = total_trials
        aggregate["param_stability"] = param_stability
        aggregate["pair"] = pair
        aggregate["timeframe"] = timeframe
        aggregate["strategy"] = strategy_class.strategy_name if hasattr(strategy_class, 'strategy_name') else str(strategy_class)

        return aggregate

    def _generate_folds(self, data, train_months, test_months):
        """Generate rolling window fold boundaries."""
        folds = []
        start = data.index[0]
        end = data.index[-1]

        train_delta = timedelta(days=train_months * 30)
        test_delta = timedelta(days=test_months * 30)

        current = start
        while current + train_delta + test_delta <= end:
            train_start = current
            train_end = current + train_delta
            test_start = train_end
            test_end = test_start + test_delta

            folds.append((train_start, train_end, test_start, test_end))
            current = test_start  # roll forward by test window

        return folds

    def _generate_param_combos(self, param_grid):
        """Generate all parameter combinations from grid."""
        if not param_grid:
            return [{}]

        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combos = [dict(zip(keys, combo)) for combo in product(*values)]

        # Cap at MAX_PARAM_COMBOS_PER_FAMILY
        if len(combos) > config.MAX_PARAM_COMBOS_PER_FAMILY:
            logger.warning(
                f"Parameter combos ({len(combos)}) exceed cap "
                f"({config.MAX_PARAM_COMBOS_PER_FAMILY}). Truncating."
            )
            combos = combos[:config.MAX_PARAM_COMBOS_PER_FAMILY]

        return combos

    def _optimize_params(self, strategy_class, train_data, param_combos,
                          pair, is_custom, all_pair_data):
        """Find best parameters on training data."""
        best_sharpe = -np.inf
        best_params = None
        best_result = None

        for params in param_combos:
            try:
                result = self._evaluate(
                    strategy_class, train_data, params, pair,
                    is_custom, all_pair_data
                )
                if result is None:
                    continue

                metrics = result.get("metrics", {})
                sharpe = metrics.get("sortino", 0)  # use Sortino as optimization target

                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = params
                    best_result = result

            except Exception as e:
                logger.debug(f"  Param combo failed: {params} - {e}")
                continue

        return best_params, best_sharpe, best_result or {"trades": [], "metrics": {}}

    def _evaluate(self, strategy_class, data, params, pair,
                   is_custom, all_pair_data):
        """Evaluate a strategy with given parameters on data."""
        try:
            if is_custom:
                return self._evaluate_custom(
                    strategy_class, data, params, pair, all_pair_data
                )
            else:
                return self._evaluate_backtesting_py(
                    strategy_class, data, params, pair
                )
        except Exception as e:
            logger.debug(f"Evaluation failed: {e}")
            return None

    def _evaluate_backtesting_py(self, strategy_class, data, params, pair):
        """Run backtesting.py strategy."""
        # Prepare data for backtesting.py (needs specific column names)
        bt_data = data[["Open", "High", "Low", "Close", "Volume"]].copy()

        # Keep extra columns that strategies might need
        for col in data.columns:
            if col.startswith("d1_") or col in ("session", "is_rollover"):
                bt_data[col] = data[col]

        # Set parameters on strategy class
        strategy_with_params = type(
            f"{strategy_class.__name__}_Parameterized",
            (strategy_class,),
            params
        )

        bt = Backtest(
            bt_data,
            strategy_with_params,
            cash=config.INITIAL_EQUITY,
            commission=0,  # we handle spread/slippage separately
            exclusive_orders=True,
            finalize_trades=True,
        )

        stats = bt.run()

        # Extract trades
        trades_df = stats._trades if hasattr(stats, '_trades') else pd.DataFrame()
        trades = []

        if not trades_df.empty:
            for _, row in trades_df.iterrows():
                trades.append({
                    "entry_time": row.get("EntryTime", None),
                    "exit_time": row.get("ExitTime", None),
                    "entry_price": row.get("EntryPrice", 0),
                    "exit_price": row.get("ExitPrice", 0),
                    "pnl": row.get("PnL", 0),
                    "pnl_pct": row.get("ReturnPct", 0),
                    "direction": "long" if row.get("Size", 0) > 0 else "short",
                    "bars_held": row.get("Duration", pd.Timedelta(0)),
                    "pair": pair,
                })

        # Extract metrics
        metrics = {
            "total_trades": len(trades),
            "total_pnl": float(stats.get("Equity Final [$]", config.INITIAL_EQUITY) - config.INITIAL_EQUITY),
            "win_rate": float(stats.get("Win Rate [%]", 0)) / 100,
            "sortino": float(stats.get("Sortino Ratio", 0)),
            "sharpe": float(stats.get("Sharpe Ratio", 0)),
            "max_drawdown": float(stats.get("Max. Drawdown [%]", 0)) / 100,
            "profit_factor": float(stats.get("Profit Factor", 0)),
            "expectancy": float(stats.get("Expectancy [%]", 0)) / 100,
            "calmar": float(stats.get("Calmar Ratio", 0)),
            "avg_trade_pnl": float(stats.get("Avg. Trade [%]", 0)) / 100,
        }

        return {"trades": trades, "metrics": metrics, "stats": stats}

    def _evaluate_custom(self, strategy_class, data, params, pair, all_pair_data):
        """Run custom strategy (carry, momentum)."""
        strategy = strategy_class(
            data=all_pair_data or {pair: data},
            equity=config.INITIAL_EQUITY,
            **params
        )
        return strategy.run()

    def _aggregate_results(self, oos_trades, is_trades, fold_results):
        """Aggregate all OOS results into combined metrics."""
        if not oos_trades:
            return self._empty_result()

        pnls = pd.Series([t.get("pnl", 0) for t in oos_trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        # Aggregate equity curve
        cumulative = pnls.cumsum() + config.INITIAL_EQUITY
        peak = cumulative.cummax()
        dd = (cumulative - peak) / peak
        max_dd = dd.min()

        # Sortino
        neg = pnls[pnls < 0]
        downside_std = neg.std() if len(neg) > 1 else 1e-10
        sortino = (pnls.mean() / downside_std) if downside_std > 0 else 0

        # Calmar
        annual_return = pnls.sum() / max(1, len(fold_results))  # rough annualization
        calmar = abs(annual_return / max_dd) if max_dd != 0 else 0

        # DD stability across folds
        fold_dds = [
            abs(f["oos_metrics"].get("max_drawdown", 0))
            for f in fold_results
            if f["oos_metrics"].get("max_drawdown") is not None
        ]
        dd_stability = np.std(fold_dds) if len(fold_dds) > 1 else 0

        # IS vs OOS Sharpe comparison
        is_sharpes = [f.get("is_sharpe", 0) for f in fold_results]
        avg_is_sharpe = np.mean(is_sharpes) if is_sharpes else 0
        sharpe_degradation = (
            1 - (sortino / avg_is_sharpe) if avg_is_sharpe > 0 else 1.0
        )

        return {
            "oos_trades": oos_trades,
            "is_trades": is_trades,
            "fold_results": fold_results,
            "aggregate_metrics": {
                "total_trades": len(oos_trades),
                "total_pnl": pnls.sum(),
                "win_rate": (pnls > 0).mean(),
                "avg_win": wins.mean() if len(wins) > 0 else 0,
                "avg_loss": losses.mean() if len(losses) > 0 else 0,
                "profit_factor": (
                    abs(wins.sum() / losses.sum())
                    if len(losses) > 0 and losses.sum() != 0
                    else float("inf") if len(wins) > 0 else 0
                ),
                "expectancy": pnls.mean(),
                "max_drawdown": max_dd,
                "sortino": sortino,
                "calmar": calmar,
                "dd_stability": dd_stability,
                "max_consecutive_losses": self._max_consecutive_losses(pnls),
                "avg_is_sharpe": avg_is_sharpe,
                "sharpe_degradation": sharpe_degradation,
            },
        }

    def _max_consecutive_losses(self, pnls):
        if len(pnls) == 0:
            return 0
        mask = pnls <= 0
        if mask.sum() == 0:
            return 0
        groups = (~mask).cumsum()
        return mask.groupby(groups).sum().max()

    def _empty_result(self):
        return {
            "oos_trades": [],
            "is_trades": [],
            "fold_results": [],
            "aggregate_metrics": {
                "total_trades": 0, "total_pnl": 0, "win_rate": 0,
                "avg_win": 0, "avg_loss": 0, "profit_factor": 0,
                "expectancy": 0, "max_drawdown": 0, "sortino": 0,
                "calmar": 0, "dd_stability": 0, "max_consecutive_losses": 0,
            },
        }
