"""
Generate deployment-ready scanner config (JSON/YAML) for live trading.
"""
import json
import os
import logging
import config

logger = logging.getLogger(__name__)


def generate_deployment_config(shortlisted: list, output_dir: str = None) -> str:
    """
    Generate JSON config for the live scanner.
    Only includes shortlisted strategies with exact rules.
    """
    if output_dir is None:
        output_dir = config.RESULTS_DIR

    os.makedirs(output_dir, exist_ok=True)

    deployment = {
        "version": "1.0",
        "account": {
            "currency": config.ACCOUNT_CURRENCY,
            "initial_equity": config.INITIAL_EQUITY,
            "per_position_risk_pct": config.PER_POSITION_RISK_PCT,
            "max_concurrent_positions": config.MAX_CONCURRENT_POSITIONS,
            "max_currency_exposure_pct": config.MAX_CURRENCY_EXPOSURE_PCT,
            "daily_portfolio_risk_pct": config.DAILY_PORTFOLIO_RISK_PCT,
        },
        "strategies": [],
        "kill_switches": {
            "max_dd_multiplier": config.KILL_DD_MULTIPLIER,
            "single_trade_max_loss": config.KILL_SINGLE_TRADE_MAX_LOSS,
            "slippage_deviation_pips": config.KILL_SLIPPAGE_DEVIATION_PIPS,
            "consecutive_losing_months": config.KILL_CONSECUTIVE_LOSING_MONTHS,
        },
        "paper_trading": config.PAPER_TRADING_DURATION,
        "reconciliation": {
            "expectancy_tolerance": config.RECON_EXPECTANCY_TOLERANCE,
            "slippage_tolerance_pips": config.RECON_SLIPPAGE_TOLERANCE_PIPS,
            "hit_rate_tolerance": config.RECON_HIT_RATE_TOLERANCE,
            "time_in_trade_tolerance": config.RECON_TIME_IN_TRADE_TOLERANCE,
        },
    }

    for r in shortlisted:
        if not r.get("shortlisted"):
            continue

        sid = r.get("strategy_id", 0)
        metrics = r.get("aggregate_metrics", {})
        best_params = {}
        if r.get("fold_results"):
            # Use params from the last fold
            best_params = r["fold_results"][-1].get("best_params", {})

        regime_map = r.get("regime_map", {})

        strategy_config = {
            "strategy_id": sid,
            "strategy_name": config.STRATEGY_NAMES.get(sid, ""),
            "family": config.get_family(sid) if sid in range(1, 19) else "unknown",
            "pair": r.get("pair", ""),
            "timeframe": r.get("timeframe", ""),
            "parameters": best_params,
            "exit_variant": r.get("exit_variant", "fixed_tp"),
            "regime_filter": regime_map,
            "session_filter": r.get("session_filter", False),
            "backtest_metrics": {
                "sortino": metrics.get("sortino", 0),
                "calmar": metrics.get("calmar", 0),
                "max_drawdown": metrics.get("max_drawdown", 0),
                "expectancy": metrics.get("expectancy", 0),
                "win_rate": metrics.get("win_rate", 0),
                "profit_factor": metrics.get("profit_factor", 0),
                "total_trades": metrics.get("total_trades", 0),
            },
            "news_buffer_minutes": config.NEWS_BUFFER_MINUTES,
        }

        deployment["strategies"].append(strategy_config)

    path = os.path.join(output_dir, "deployment_config.json")
    with open(path, "w") as f:
        json.dump(deployment, f, indent=2, default=str)

    logger.info(f"Deployment config saved to {path}")
    return path


def print_deployment_summary(shortlisted: list):
    """Print deployment-ready shortlist to terminal."""
    BOLD = "\033[1m"
    GREEN = "\033[92m"
    RESET = "\033[0m"

    print(f"\n{BOLD}{GREEN}{'='*80}")
    print("DEPLOYMENT-READY SHORTLIST")
    print(f"{'='*80}{RESET}\n")

    for r in shortlisted:
        if not r.get("shortlisted"):
            continue

        sid = r.get("strategy_id", 0)
        metrics = r.get("aggregate_metrics", {})
        name = config.STRATEGY_NAMES.get(sid, "")

        print(f"{GREEN}Strategy {sid}: {name}{RESET}")
        print(f"  Pair: {r.get('pair', '')} | TF: {r.get('timeframe', '')}")
        print(f"  Sortino: {metrics.get('sortino', 0):.2f} | "
              f"Calmar: {metrics.get('calmar', 0):.2f} | "
              f"MaxDD: {abs(metrics.get('max_drawdown', 0)):.1%}")
        print(f"  Win Rate: {metrics.get('win_rate', 0):.1%} | "
              f"PF: {metrics.get('profit_factor', 0):.2f} | "
              f"Trades: {metrics.get('total_trades', 0)}")
        print()

    print(f"{BOLD}Total deployed: {sum(1 for r in shortlisted if r.get('shortlisted'))}")
    print(f"Config saved to: {config.RESULTS_DIR}/deployment_config.json{RESET}\n")
