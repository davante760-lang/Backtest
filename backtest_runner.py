#!/usr/bin/env python3
"""
Main orchestrator for the Forex Strategy Tournament.
Runs the full 11-step pipeline from data fetch to deployment config.

Usage: python backtest_runner.py
"""
import sys
import os
import time
import logging
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import numpy as np
import pandas as pd

from data.fetcher import DataManager
from data.validator import validate_data
from hypothesis_registry import HypothesisRegistry
from regime.detector import build_regime_series, merge_regime_to_intraday
from regime.filter import RegimeFilter
from validation.walk_forward import WalkForwardEngine
from validation.statistics import (
    deflated_sharpe_ratio, block_bootstrap, monte_carlo_equity,
    null_hypothesis_test, compute_tail_ratio, compute_recovery_factor,
)
from validation.holdout import HoldoutValidator
from ranking.filters import apply_filters
from ranking.ranker import rank_strategies
from ranking.sensitivity import slippage_sensitivity, signal_decay_analysis
from portfolio.simulator import PortfolioSimulator
from portfolio.exposure import build_exposure_timeline
from execution.stress_test import flash_crash_test
from output.reports import (
    generate_leaderboard_csv, print_terminal_table,
    generate_regime_breakdown, generate_trade_log, print_summary_stats,
)
from output.plots import (
    plot_equity_curve, plot_exposure_heatmap, plot_drawdown,
    plot_slippage_sensitivity, plot_parameter_stability,
)
from output.deployment_config import generate_deployment_config, print_deployment_summary

# Strategy imports
from strategies.ema_cross_adx import EMACrossADX_9_21, EMACrossADX_20_50
from strategies.supertrend import Supertrend as SupertrendStrategy
from strategies.ema_trailing import EMATrailing
from strategies.donchian_breakout import DonchianBreakout
from strategies.bollinger_squeeze import BollingerSqueeze as BollingerSqueezeBreakout
from strategies.bollinger_rsi_revert import BollingerRSIRevert
from strategies.stochastic_range import StochasticRange
from strategies.macd_momentum import MACDMomentum
from strategies.rsi_divergence import RSIDivergence
from strategies.daily_trend_h1 import DailyTrendH1
from strategies.carry import CarryStrategy
from strategies.currency_momentum import CurrencyMomentumStrategy
from strategies.london_breakout import LondonBreakout
from strategies.atr_expansion import ATRExpansionMomentum
from strategies.random_control import RandomControl
from strategies.sign_flip_control import create_sign_flipped_strategy
from strategies.flat_control import FlatControl

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(config.RESULTS_DIR, "run.log"), mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# Strategy registry: maps strategy_id to (class, param_grid_key, is_custom)
STRATEGY_REGISTRY = {
    1: (EMACrossADX_9_21, "ema_cross_9_21", False),
    2: (EMACrossADX_20_50, "ema_cross_20_50", False),
    3: (SupertrendStrategy, "supertrend", False),
    4: (EMATrailing, "ema_trailing", False),
    5: (DonchianBreakout, "donchian", False),
    6: (BollingerSqueezeBreakout, "bollinger_squeeze", False),
    7: (BollingerRSIRevert, "bollinger_rsi", False),
    8: (StochasticRange, "stochastic", False),
    9: (MACDMomentum, "macd", False),
    10: (RSIDivergence, "rsi_divergence", False),
    11: (DailyTrendH1, "daily_trend_h1", False),
    12: (CarryStrategy, None, True),
    13: (CurrencyMomentumStrategy, None, True),
    14: (LondonBreakout, "london_breakout", False),
    15: (ATRExpansionMomentum, "atr_expansion", False),
    16: (RandomControl, None, False),
    18: (FlatControl, None, False),
}


def main():
    start_time = time.time()
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    print("\n" + "=" * 80)
    print("FOREX STRATEGY TOURNAMENT")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"DEV_ONLY: {config.DEV_ONLY}")
    print("=" * 80 + "\n")

    # ── STEP 1: Validate pre-registered hypothesis config ─────────
    print("[1/11] Registering hypothesis config...")
    registry = HypothesisRegistry()
    hypothesis = registry.register_hypothesis()
    config_hash = hypothesis["config_hash"]
    print(f"  Config hash: {config_hash[:16]}...")

    # Verify hash matches
    assert registry.verify_config(config_hash), "Config hash mismatch!"
    print("  Config hash verified.")

    # ── STEP 2: Fetch / validate / normalize data ─────────────────
    print("\n[2/11] Fetching and validating data...")
    data_manager = DataManager()

    # For DEV_ONLY, use a subset of pairs for speed
    if config.DEV_ONLY:
        test_pairs = config.MAJORS[:3]  # EUR_USD, GBP_USD, USD_JPY
        test_timeframes = ["H1", "H4"]
        print(f"  DEV_ONLY mode: using {test_pairs} x {test_timeframes}")
    else:
        test_pairs = config.ALL_PAIRS
        test_timeframes = config.ALL_TIMEFRAMES

    all_data = data_manager.get_all_data(
        pairs=test_pairs,
        timeframes=test_timeframes + (["D1"] if "D1" not in test_timeframes else []),
        validate=True,
    )
    print(f"  Loaded {len(all_data)} datasets")

    # ── STEP 3: Split holdout ─────────────────────────────────────
    print("\n[3/11] Splitting holdout data...")
    holdout_validator = HoldoutValidator(config_hash)
    dev_data, holdout_data = holdout_validator.split_data(all_data)
    print(f"  Dev data: {sum(len(v) for v in dev_data.values())} total bars")
    print(f"  Holdout data: {sum(len(v) for v in holdout_data.values())} total bars")

    # ── STEP 4: Build regime data ─────────────────────────────────
    print("\n[4/11] Building regime data...")
    regime_data = {}
    for (pair, tf), df in dev_data.items():
        if tf == "D1":
            regime_df = build_regime_series(df)
            regime_data[pair] = regime_df
            print(f"  {pair} D1: regime series built ({len(regime_df)} bars)")

    # Merge regime to intraday data
    for (pair, tf), df in list(dev_data.items()):
        if tf in ("H1", "H4") and pair in regime_data:
            dev_data[(pair, tf)] = merge_regime_to_intraday(df, regime_data[pair])

    # ── STEP 5: Run walk-forward for all strategies ───────────────
    print("\n[5/11] Running walk-forward analysis...")
    wf_engine = WalkForwardEngine()
    all_results = []
    total_combos = 0

    for sid, (strategy_class, grid_key, is_custom) in STRATEGY_REGISTRY.items():
        strategy_name = config.STRATEGY_NAMES.get(sid, f"Strategy {sid}")

        if is_custom:
            # Custom strategies use all D1 data
            print(f"\n  Strategy {sid}: {strategy_name} (custom)")
            d1_data = {k: v for k, v in dev_data.items()
                       if (isinstance(k, tuple) and k[1] == "D1") or not isinstance(k, tuple)}

            if not d1_data:
                print(f"    Skipping: no D1 data")
                continue

            param_grid = config.PARAMETER_GRIDS.get(grid_key, {}) if grid_key else {}

            wf_result = wf_engine.run_walk_forward(
                strategy_class, list(d1_data.values())[0],
                param_grid, "ALL", "D1",
                is_custom=True, all_pair_data=d1_data,
            )

            wf_result["strategy_id"] = sid
            wf_result["strategy_class"] = strategy_class
            all_results.append(wf_result)
            total_combos += wf_result.get("total_trials", 0)
            print(f"    OOS trades: {wf_result['aggregate_metrics'].get('total_trades', 0)}")
            continue

        # Standard backtesting.py strategies
        param_grid = config.PARAMETER_GRIDS.get(grid_key, {}) if grid_key else {}

        for pair in test_pairs:
            for tf in [t for t in test_timeframes if t != "D1"]:
                key = (pair, tf)
                if key not in dev_data:
                    continue

                df = dev_data[key]
                if len(df) < 200:
                    continue

                # Test both exit variants for strategies 1-11, 14-15
                exit_variants = config.EXIT_VARIANTS if sid in config.BACKTESTING_PY_STRATEGIES else ["fixed_tp"]

                for variant in exit_variants:
                    variant_grid = param_grid.copy()
                    variant_grid["exit_variant"] = [variant]

                    combo_name = f"S{sid} {pair} {tf} {variant}"
                    print(f"  {combo_name}...", end=" ", flush=True)

                    wf_result = wf_engine.run_walk_forward(
                        strategy_class, df, variant_grid, pair, tf,
                    )

                    wf_result["strategy_id"] = sid
                    wf_result["strategy_class"] = strategy_class
                    wf_result["exit_variant"] = variant
                    all_results.append(wf_result)
                    total_combos += wf_result.get("total_trials", 0)

                    trades = wf_result["aggregate_metrics"].get("total_trades", 0)
                    sortino = wf_result["aggregate_metrics"].get("sortino", 0)
                    print(f"trades={trades}, sortino={sortino:.2f}")

    print(f"\n  Total strategy/pair/tf/variant combos evaluated: {len(all_results)}")
    print(f"  Total parameter trials: {total_combos}")

    # ── STEP 6: Compute statistics ────────────────────────────────
    print("\n[6/11] Computing statistics (DSR, bootstrap, Monte Carlo, null test)...")

    for r in all_results:
        oos_trades = r.get("oos_trades", [])
        pnls = [t.get("pnl", 0) for t in oos_trades]

        if len(pnls) < 5:
            r["dsr"] = {"dsr": 0, "p_value": 1.0, "passes": False}
            r["bootstrap"] = {"bootstrap_lower_expectancy": 0}
            r["monte_carlo"] = {}
            r["null_test"] = {"passes_null": False}
            continue

        pnl_array = np.array(pnls)

        # DSR
        sortino = r["aggregate_metrics"].get("sortino", 0)
        skew = float(pd.Series(pnls).skew()) if len(pnls) > 3 else 0
        kurt = float(pd.Series(pnls).kurtosis()) + 3 if len(pnls) > 3 else 3

        r["dsr"] = deflated_sharpe_ratio(
            sortino, r.get("total_trials", 1), len(pnls), skew, kurt
        )

        # Bootstrap
        r["bootstrap"] = block_bootstrap(pnls)

        # Monte Carlo
        r["monte_carlo"] = monte_carlo_equity(pnls)

        # Null hypothesis
        r["null_test"] = null_hypothesis_test(pnls)

        sid = r.get("strategy_id", 0)
        dsr_val = r["dsr"]["dsr"]
        p_val = r["dsr"]["p_value"]
        print(f"  S{sid} {r.get('pair','')} {r.get('timeframe','')}: "
              f"DSR={dsr_val:.2f} (p={p_val:.4f}), "
              f"null_passes={r['null_test'].get('passes_null', False)}")

    # ── STEP 7: Filter and rank ───────────────────────────────────
    print("\n[7/11] Filtering and ranking strategies...")

    passed = apply_filters(all_results)
    print(f"  {len(passed)} / {len(all_results)} passed Stage 1 filters")

    ranked = rank_strategies(passed)
    print(f"  Ranking complete. Top 5:")
    for r in ranked[:5]:
        sid = r.get("strategy_id", 0)
        name = config.STRATEGY_NAMES.get(sid, "")
        sortino = r.get("aggregate_metrics", {}).get("sortino", 0)
        print(f"    #{r.get('rank', '?')} S{sid} {name}: Sortino={sortino:.2f}")

    # ── STEP 8: Portfolio simulation ──────────────────────────────
    print("\n[8/11] Running portfolio simulation...")

    shortlisted = [r for r in ranked if r.get("shortlisted")]
    if shortlisted:
        portfolio_sim = PortfolioSimulator()
        portfolio_result = portfolio_sim.run(shortlisted, dev_data)
        port_metrics = portfolio_result.get("metrics", {})
        print(f"  Portfolio Sortino: {port_metrics.get('sortino', 0):.2f}")
        print(f"  Portfolio MaxDD: {abs(port_metrics.get('max_drawdown', 0)):.1%}")
        print(f"  Portfolio Trades: {port_metrics.get('total_trades', 0)}")
    else:
        portfolio_result = None
        print("  No strategies shortlisted for portfolio simulation")

    # ── STEP 9: Holdout validation ────────────────────────────────
    print("\n[9/11] Opening holdout for survivors...")

    if shortlisted and holdout_validator.unlock_holdout(config_hash):
        for r in shortlisted:
            sid = r.get("strategy_id", 0)
            pair = r.get("pair", "")
            tf = r.get("timeframe", "")
            is_custom = sid in [s for s, (_, _, ic) in STRATEGY_REGISTRY.items() if ic]

            key = (pair, tf)
            h_data = holdout_data.get(key)
            if h_data is None or len(h_data) < 20:
                r["holdout"] = {"passed": False, "reason": "insufficient_holdout_data"}
                continue

            strategy_class = r.get("strategy_class")
            if strategy_class is None:
                continue

            best_params = {}
            if r.get("fold_results"):
                best_params = r["fold_results"][-1].get("best_params", {})

            holdout_result = holdout_validator.evaluate_holdout(
                strategy_class, h_data, best_params, pair, tf,
                is_custom=is_custom,
            )
            r["holdout"] = holdout_result
            status = "PASS" if holdout_result["passed"] else "FAIL"
            print(f"  S{sid} {pair} {tf}: Holdout {status} "
                  f"(DD={abs(holdout_result.get('max_drawdown', 0)):.1%})")
    else:
        print("  Holdout validation skipped (no shortlisted strategies or hash mismatch)")

    # ── STEP 10: Stress tests ─────────────────────────────────────
    print("\n[10/11] Running stress tests...")

    for r in ranked[:5]:  # top 5 only
        sid = r.get("strategy_id", 0)
        oos_trades = r.get("oos_trades", [])
        if oos_trades:
            stress = flash_crash_test(oos_trades, config.INITIAL_EQUITY)
            r["stress_test"] = stress
            print(f"  S{sid}: Flash crash test: {stress['recommendation']}")

    # Slippage sensitivity
    sensitivity_df = slippage_sensitivity(ranked[:10])
    if not sensitivity_df.empty:
        fragile = sensitivity_df[sensitivity_df["fragile"] == True] if "fragile" in sensitivity_df.columns else pd.DataFrame()
        if len(fragile) > 0:
            print(f"  WARNING: {len(fragile)} strategies fragile under 1.0 pip slippage")

    # ── STEP 11: Generate all outputs ─────────────────────────────
    print("\n[11/11] Generating outputs...")

    # Leaderboard
    generate_leaderboard_csv(ranked)

    # Terminal table
    print_terminal_table(ranked)

    # Regime breakdown
    generate_regime_breakdown(ranked)

    # Equity curves for top strategies
    for r in ranked[:5]:
        sid = r.get("strategy_id", 0)
        oos_trades = r.get("oos_trades", [])
        if oos_trades:
            eq = [config.INITIAL_EQUITY]
            for t in oos_trades:
                eq.append(eq[-1] + t.get("pnl", 0))
            plot_equity_curve(
                eq,
                title=f"S{sid} {config.STRATEGY_NAMES.get(sid, '')} OOS Equity",
                output_path=os.path.join(config.RESULTS_DIR, f"equity_s{sid}.png"),
            )
            plot_drawdown(
                eq,
                title=f"S{sid} Drawdown",
                output_path=os.path.join(config.RESULTS_DIR, f"drawdown_s{sid}.png"),
            )

    # Slippage sensitivity plot
    if not sensitivity_df.empty:
        plot_slippage_sensitivity(
            sensitivity_df,
            output_path=os.path.join(config.RESULTS_DIR, "slippage_sensitivity.png"),
        )

    # Parameter stability for top strategies
    for r in ranked[:5]:
        sid = r.get("strategy_id", 0)
        param_stability = r.get("param_stability", [])
        if param_stability:
            param_names = list(param_stability[0].keys()) if param_stability else []
            plot_parameter_stability(
                param_stability, param_names,
                title=f"S{sid} Parameter Stability",
                output_path=os.path.join(config.RESULTS_DIR, f"param_stability_s{sid}.png"),
            )

    # Portfolio equity curve
    if portfolio_result:
        plot_equity_curve(
            portfolio_result["equity_curve"],
            title="Portfolio Equity Curve",
            output_path=os.path.join(config.RESULTS_DIR, "portfolio_equity.png"),
        )

        # Exposure heatmap
        exposure_timeline = build_exposure_timeline(
            portfolio_result["trades"],
            portfolio_result["equity_curve"],
        )
        if not exposure_timeline.empty:
            plot_exposure_heatmap(
                exposure_timeline,
                title="Portfolio Currency Exposure",
                output_path=os.path.join(config.RESULTS_DIR, "exposure_heatmap.png"),
            )

    # Deployment config
    if shortlisted:
        generate_deployment_config(ranked)
        print_deployment_summary(ranked)

    # Trade logs for shortlisted
    for r in ranked:
        if r.get("shortlisted"):
            oos_trades = r.get("oos_trades", [])
            if oos_trades:
                generate_trade_log(
                    oos_trades, r.get("strategy_id", 0), r.get("pair", ""),
                )

    # Log experiment
    data_snapshot = registry.get_data_snapshot(all_data)
    registry.log_experiment(config_hash, {
        "random_seed": 42,
        "data_snapshot": data_snapshot,
        "results_summary": {
            "total_combos": len(all_results),
            "passed_filters": len(passed),
            "shortlisted": len(shortlisted),
            "total_trials": total_combos,
        },
    })

    # Final timing
    elapsed = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"Tournament complete in {elapsed:.1f} seconds")
    print(f"Results saved to: {config.RESULTS_DIR}/")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
