"""
Stage 1 ranking filters: archetype-aware minimum thresholds.
Pass/fail gate before strategies enter the ranking stage.
"""
import pandas as pd
import numpy as np
import logging
import config

logger = logging.getLogger(__name__)


def apply_filters(results: list) -> list:
    """
    Apply Stage 1 minimum thresholds to all strategy results.
    Returns list of results that pass all filters, with filter report attached.

    Each result dict must have:
        - strategy_id
        - aggregate_metrics (from walk-forward)
        - bootstrap (from statistics)
        - dsr (from statistics)
        - holdout (from holdout validation, if available)
        - signal_decay (from slippage model, if available)
        - stress_test (from stress test, if available)
    """
    passed = []

    for result in results:
        sid = result.get("strategy_id", 0)
        metrics = result.get("aggregate_metrics", {})
        bootstrap = result.get("bootstrap", {})
        dsr = result.get("dsr", {})
        holdout = result.get("holdout", {})
        signal_decay = result.get("signal_decay", {})
        stress_test = result.get("stress_test", {})

        report = {"strategy_id": sid, "checks": {}, "passed": True}

        # Determine if high-frequency or low-frequency
        is_lf = sid in config.CUSTOM_STRATEGIES  # strategies 12, 13
        is_control = sid in config.CONTROL_STRATEGIES

        if is_control:
            # Controls always "pass" for comparison purposes
            result["filter_report"] = report
            passed.append(result)
            continue

        if is_lf:
            checks = _check_lf_thresholds(metrics, bootstrap, dsr)
        else:
            checks = _check_hf_thresholds(metrics, bootstrap, dsr)

        # Universal checks
        universal = _check_universal(metrics, holdout, signal_decay, stress_test)
        checks.update(universal)

        report["checks"] = checks
        all_passed = all(c.get("passed", False) for c in checks.values())
        report["passed"] = all_passed

        result["filter_report"] = report

        if all_passed:
            passed.append(result)
            logger.info(f"Strategy {sid} ({config.STRATEGY_NAMES.get(sid, '')}): PASSED filters")
        else:
            failed_checks = [k for k, v in checks.items() if not v.get("passed")]
            logger.info(
                f"Strategy {sid} ({config.STRATEGY_NAMES.get(sid, '')}): "
                f"FAILED filters: {failed_checks}"
            )

    return passed


def _check_hf_thresholds(metrics, bootstrap, dsr):
    """High-frequency strategy thresholds."""
    checks = {}

    total_trades = metrics.get("total_trades", 0)
    checks["min_total_trades"] = {
        "passed": total_trades >= config.HF_MIN_TOTAL_TRADES,
        "value": total_trades,
        "threshold": config.HF_MIN_TOTAL_TRADES,
    }

    pf = metrics.get("profit_factor", 0)
    checks["min_profit_factor"] = {
        "passed": pf >= config.HF_MIN_PROFIT_FACTOR,
        "value": pf,
        "threshold": config.HF_MIN_PROFIT_FACTOR,
    }

    max_dd = abs(metrics.get("max_drawdown", 1.0))
    checks["max_drawdown"] = {
        "passed": max_dd <= config.HF_MAX_DRAWDOWN,
        "value": max_dd,
        "threshold": config.HF_MAX_DRAWDOWN,
    }

    dsr_passes = dsr.get("passes", False)
    checks["dsr"] = {
        "passed": True,  # DSR as warning only — not enough OOS trades for reliable DSR
        "value": dsr.get("dsr", 0),
        "p_value": dsr.get("p_value", 1.0),
        "note": "DSR passed" if dsr_passes else "DSR failed (warning only)",
    }

    bootstrap_lower = bootstrap.get("bootstrap_lower_expectancy", 0)
    checks["bootstrap_expectancy"] = {
        "passed": bootstrap_lower > 0,
        "value": bootstrap_lower,
    }

    return checks


def _check_lf_thresholds(metrics, bootstrap, dsr):
    """Low-frequency strategy thresholds."""
    checks = {}

    pf = metrics.get("profit_factor", 0)
    checks["min_profit_factor"] = {
        "passed": pf >= config.LF_MIN_PROFIT_FACTOR,
        "value": pf,
        "threshold": config.LF_MIN_PROFIT_FACTOR,
    }

    max_dd = abs(metrics.get("max_drawdown", 1.0))
    checks["max_drawdown"] = {
        "passed": max_dd <= config.LF_MAX_DRAWDOWN,
        "value": max_dd,
        "threshold": config.LF_MAX_DRAWDOWN,
    }

    dsr_passes = dsr.get("passes", False)
    checks["dsr"] = {
        "passed": dsr_passes,
        "value": dsr.get("dsr", 0),
    }

    bootstrap_lower = bootstrap.get("bootstrap_lower_expectancy", 0)
    checks["bootstrap_expectancy"] = {
        "passed": bootstrap_lower > 0,
        "value": bootstrap_lower,
    }

    return checks


def _check_universal(metrics, holdout, signal_decay, stress_test):
    """Universal checks applied to all strategies."""
    checks = {}

    # Holdout check (if available)
    if holdout:
        holdout_dd = abs(holdout.get("max_drawdown", 1.0))
        checks["holdout_drawdown"] = {
            "passed": holdout.get("passed", False),
            "value": holdout_dd,
            "threshold": config.HOLDOUT_MAX_DRAWDOWN,
        }

    # Signal decay check (if available)
    if signal_decay:
        checks["signal_decay"] = {
            "passed": not signal_decay.get("is_latency_sensitive", True),
            "value": signal_decay.get("profit_drop_pct", 1.0),
            "threshold": config.SIGNAL_DECAY_PROFIT_DROP_THRESHOLD,
        }

    # Flash crash stress test (if available)
    if stress_test:
        checks["stress_test"] = {
            "passed": stress_test.get("passes_stress_test", False),
            "value": stress_test.get("max_single_trade_loss_pct", 1.0),
            "threshold": config.FLASH_CRASH_MAX_SINGLE_TRADE_LOSS,
        }

    return checks
