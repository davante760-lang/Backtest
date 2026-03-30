"""
Output reports: leaderboard CSV, terminal tables, regime breakdowns.
"""
import pandas as pd
import numpy as np
import os
import logging
import config

logger = logging.getLogger(__name__)


def generate_leaderboard_csv(results: list, output_dir: str = None) -> str:
    """Generate master leaderboard CSV with all combos and metrics."""
    if output_dir is None:
        output_dir = config.RESULTS_DIR

    os.makedirs(output_dir, exist_ok=True)

    records = []
    for r in results:
        sid = r.get("strategy_id", 0)
        metrics = r.get("aggregate_metrics", {})
        rd = r.get("ranking_data", {})
        dsr = r.get("dsr", {})
        bootstrap = r.get("bootstrap", {})

        records.append({
            "rank": r.get("rank", 999),
            "strategy_id": sid,
            "strategy_name": config.STRATEGY_NAMES.get(sid, f"Strategy {sid}"),
            "family": config.get_family(sid) if sid in range(1, 19) else "unknown",
            "pair": r.get("pair", ""),
            "timeframe": r.get("timeframe", ""),
            "exit_variant": r.get("exit_variant", ""),
            "total_trades": metrics.get("total_trades", 0),
            "total_pnl": metrics.get("total_pnl", 0),
            "win_rate": metrics.get("win_rate", 0),
            "profit_factor": metrics.get("profit_factor", 0),
            "expectancy": metrics.get("expectancy", 0),
            "sortino": metrics.get("sortino", 0),
            "calmar": metrics.get("calmar", 0),
            "max_drawdown": metrics.get("max_drawdown", 0),
            "dd_stability": metrics.get("dd_stability", 0),
            "max_consecutive_losses": metrics.get("max_consecutive_losses", 0),
            "tail_ratio": rd.get("tail_ratio", 0),
            "recovery_factor": rd.get("recovery_factor", 0),
            "dsr": dsr.get("dsr", 0),
            "dsr_p_value": dsr.get("p_value", 1.0),
            "bootstrap_5th_expectancy": bootstrap.get("bootstrap_lower_expectancy", 0),
            "shortlisted": r.get("shortlisted", False),
            "diversity_passed": r.get("diversity_passed", True),
        })

    df = pd.DataFrame(records)
    df = df.sort_values("rank")

    path = os.path.join(output_dir, "leaderboard.csv")
    df.to_csv(path, index=False)
    logger.info(f"Leaderboard saved to {path}")

    return path


def print_terminal_table(results: list, top_n: int = 20):
    """Print colored terminal table of top strategies."""
    # ANSI color codes
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    print(f"\n{BOLD}{'='*120}")
    print("FOREX STRATEGY TOURNAMENT — LEADERBOARD")
    print(f"{'='*120}{RESET}\n")

    header = (
        f"{'Rank':>4} {'Strategy':<30} {'Pair':<10} {'TF':<4} "
        f"{'Trades':>6} {'WinRate':>7} {'PF':>6} {'Sortino':>8} "
        f"{'Calmar':>7} {'MaxDD':>7} {'Expectancy':>10} {'Status':<10}"
    )
    print(f"{BOLD}{header}{RESET}")
    print("-" * 120)

    sorted_results = sorted(results, key=lambda r: r.get("rank", 999))

    for r in sorted_results[:top_n]:
        sid = r.get("strategy_id", 0)
        metrics = r.get("aggregate_metrics", {})
        rank = r.get("rank", 999)

        # Determine color
        filter_report = r.get("filter_report", {})
        shortlisted = r.get("shortlisted", False)

        if shortlisted:
            color = GREEN
            status = "DEPLOY"
        elif filter_report.get("passed", False):
            color = YELLOW
            status = "PASSED"
        else:
            color = RED
            status = "FAILED"

        if sid in config.CONTROL_STRATEGIES:
            color = RESET
            status = "CONTROL"

        name = config.STRATEGY_NAMES.get(sid, f"Strategy {sid}")
        pair = r.get("pair", "")[:10]
        tf = r.get("timeframe", "")

        line = (
            f"{rank:>4} {name:<30} {pair:<10} {tf:<4} "
            f"{metrics.get('total_trades', 0):>6} "
            f"{metrics.get('win_rate', 0):>6.1%} "
            f"{metrics.get('profit_factor', 0):>6.2f} "
            f"{metrics.get('sortino', 0):>8.2f} "
            f"{metrics.get('calmar', 0):>7.2f} "
            f"{abs(metrics.get('max_drawdown', 0)):>6.1%} "
            f"{metrics.get('expectancy', 0):>10.4f} "
            f"{status:<10}"
        )
        print(f"{color}{line}{RESET}")

    print(f"\n{BOLD}Total strategies evaluated: {len(results)}")
    shortlisted_count = sum(1 for r in results if r.get("shortlisted"))
    print(f"Shortlisted for deployment: {shortlisted_count}{RESET}\n")


def generate_regime_breakdown(results: list, output_dir: str = None) -> str:
    """Generate regime-segmented performance breakdown for top strategies."""
    if output_dir is None:
        output_dir = config.RESULTS_DIR

    os.makedirs(output_dir, exist_ok=True)

    records = []
    for r in results[:20]:  # top 20 only
        sid = r.get("strategy_id", 0)
        oos_trades = r.get("oos_trades", [])

        if not oos_trades:
            continue

        df = pd.DataFrame(oos_trades)
        if "regime_bucket" not in df.columns:
            continue

        for bucket, group in df.groupby("regime_bucket"):
            pnl = group["pnl"]
            neg = pnl[pnl < 0]
            down_std = neg.std() if len(neg) > 1 else 1e-10

            records.append({
                "strategy_id": sid,
                "strategy_name": config.STRATEGY_NAMES.get(sid, ""),
                "pair": r.get("pair", ""),
                "regime_bucket": bucket,
                "trades": len(group),
                "win_rate": (pnl > 0).mean(),
                "expectancy": pnl.mean(),
                "sortino": pnl.mean() / down_std if down_std > 0 else 0,
                "total_pnl": pnl.sum(),
            })

    df = pd.DataFrame(records)
    path = os.path.join(output_dir, "regime_breakdown.csv")
    df.to_csv(path, index=False)
    logger.info(f"Regime breakdown saved to {path}")

    return path


def generate_trade_log(trades: list, strategy_id: int,
                        pair: str, output_dir: str = None) -> str:
    """Generate per-strategy trade log CSV."""
    if output_dir is None:
        output_dir = config.RESULTS_DIR

    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(trades)
    filename = f"trade_log_s{strategy_id}_{pair}.csv"
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False)

    return path


def print_summary_stats(result: dict):
    """Print summary statistics card for a single strategy."""
    sid = result.get("strategy_id", 0)
    metrics = result.get("aggregate_metrics", {})
    bootstrap = result.get("bootstrap", {})
    dsr = result.get("dsr", {})

    name = config.STRATEGY_NAMES.get(sid, f"Strategy {sid}")

    print(f"\n{'='*60}")
    print(f"  {name} — {result.get('pair', '')} {result.get('timeframe', '')}")
    print(f"{'='*60}")
    print(f"  Total Trades:        {metrics.get('total_trades', 0)}")
    print(f"  Win Rate:            {metrics.get('win_rate', 0):.1%}")
    print(f"  Profit Factor:       {metrics.get('profit_factor', 0):.2f}")
    print(f"  Expectancy:          {metrics.get('expectancy', 0):.4f}")
    print(f"  Sortino:             {metrics.get('sortino', 0):.2f}")
    print(f"  Calmar:              {metrics.get('calmar', 0):.2f}")
    print(f"  Max Drawdown:        {abs(metrics.get('max_drawdown', 0)):.1%}")
    print(f"  Max Consec Losses:   {metrics.get('max_consecutive_losses', 0)}")
    print(f"  DSR:                 {dsr.get('dsr', 0):.2f} (p={dsr.get('p_value', 1):.4f})")

    if bootstrap:
        exp = bootstrap.get("expectancy", {})
        print(f"  Bootstrap Exp 95%CI: [{exp.get('p5', 0):.4f}, {exp.get('p95', 0):.4f}]")

    print(f"{'='*60}\n")
