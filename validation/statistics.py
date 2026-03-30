"""
Statistical validation: Deflated Sharpe Ratio (DSR), block bootstrap,
Monte Carlo equity simulation, null hypothesis test.
"""
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
import logging
import config

logger = logging.getLogger(__name__)


def deflated_sharpe_ratio(observed_sharpe: float, total_trials: int,
                           n_observations: int, skewness: float = 0,
                           kurtosis: float = 3) -> dict:
    """
    Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).
    Adjusts Sharpe for total number of trials (multiple testing).

    Args:
        observed_sharpe: The observed Sharpe ratio
        total_trials: Total number of strategy/param combos tried
        n_observations: Number of return observations
        skewness: Skewness of returns
        kurtosis: Excess kurtosis of returns

    Returns:
        dict with DSR, p-value, and pass/fail
    """
    if total_trials <= 0 or n_observations <= 0:
        return {"dsr": 0, "p_value": 1.0, "passes": False}

    # Expected maximum Sharpe under null (Euler-Mascheroni approximation)
    euler_mascheroni = 0.5772156649
    expected_max_sharpe = (
        (1 - euler_mascheroni) * scipy_stats.norm.ppf(1 - 1 / total_trials)
        + euler_mascheroni * scipy_stats.norm.ppf(1 - 1 / (total_trials * np.e))
    )

    # Standard error of Sharpe ratio
    se_sharpe = np.sqrt(
        (1 + 0.5 * observed_sharpe**2 - skewness * observed_sharpe
         + ((kurtosis - 3) / 4) * observed_sharpe**2) / n_observations
    )

    if se_sharpe <= 0:
        return {"dsr": 0, "p_value": 1.0, "passes": False}

    # DSR: probability that observed Sharpe > expected max under null
    dsr_stat = (observed_sharpe - expected_max_sharpe) / se_sharpe
    p_value = 1 - scipy_stats.norm.cdf(dsr_stat)

    return {
        "dsr": dsr_stat,
        "p_value": p_value,
        "passes": p_value < config.DSR_CONFIDENCE_P,
        "expected_max_sharpe": expected_max_sharpe,
        "se_sharpe": se_sharpe,
        "total_trials": total_trials,
    }


def block_bootstrap(trade_pnls: list, n_iterations: int = None,
                     block_size: int = None) -> dict:
    """
    Block bootstrap to generate confidence intervals.
    Preserves time dependence by resampling blocks.

    Args:
        trade_pnls: List of trade PnL values
        n_iterations: Number of bootstrap iterations
        block_size: Size of contiguous blocks to resample

    Returns:
        dict with confidence intervals for key metrics
    """
    if n_iterations is None:
        n_iterations = config.BOOTSTRAP_ITERATIONS
    if block_size is None:
        block_size = config.BOOTSTRAP_BLOCK_SIZE

    pnls = np.array(trade_pnls)
    n = len(pnls)

    if n < block_size:
        block_size = max(1, n // 2)

    if n < 5:
        return _empty_bootstrap()

    rng = np.random.RandomState(42)

    # Generate block bootstrap samples
    sharpes = []
    sortinos = []
    expectancies = []
    profit_factors = []
    max_drawdowns = []

    n_blocks = max(1, n // block_size)

    for _ in range(n_iterations):
        # Sample blocks with replacement
        block_starts = rng.randint(0, max(1, n - block_size + 1), size=n_blocks)
        sample = np.concatenate([
            pnls[start:start + block_size] for start in block_starts
        ])[:n]  # trim to original length

        if len(sample) == 0:
            continue

        # Calculate metrics on bootstrap sample
        mean_ret = sample.mean()
        std_ret = sample.std()
        neg = sample[sample < 0]
        down_std = neg.std() if len(neg) > 1 else 1e-10

        sharpes.append(mean_ret / std_ret if std_ret > 0 else 0)
        sortinos.append(mean_ret / down_std if down_std > 0 else 0)
        expectancies.append(mean_ret)

        wins = sample[sample > 0].sum()
        losses_sum = abs(sample[sample <= 0].sum())
        profit_factors.append(
            wins / losses_sum if losses_sum > 0 else float("inf")
        )

        # Max drawdown
        cumulative = np.cumsum(sample)
        peak = np.maximum.accumulate(cumulative)
        dd = cumulative - peak
        max_drawdowns.append(dd.min())

    def ci(values, pct=5):
        arr = np.array([v for v in values if np.isfinite(v)])
        if len(arr) < 10:
            return {"mean": 0, f"p{pct}": 0, f"p{100-pct}": 0}
        return {
            "mean": float(np.mean(arr)),
            f"p{pct}": float(np.percentile(arr, pct)),
            f"p{100-pct}": float(np.percentile(arr, 100 - pct)),
        }

    return {
        "sharpe": ci(sharpes),
        "sortino": ci(sortinos),
        "expectancy": ci(expectancies),
        "profit_factor": ci(profit_factors),
        "max_drawdown": ci(max_drawdowns),
        "n_iterations": n_iterations,
        "block_size": block_size,
        "bootstrap_lower_expectancy": ci(expectancies).get("p5", 0),
    }


def monte_carlo_equity(trade_pnls: list, initial_equity: float = None,
                        n_iterations: int = None) -> dict:
    """
    Monte Carlo simulation: shuffle trade order to estimate worst-case paths.
    Reports 5th percentile max drawdown.

    Args:
        trade_pnls: List of trade PnL values
        initial_equity: Starting equity
        n_iterations: Number of simulations

    Returns:
        dict with drawdown distribution and percentiles
    """
    if initial_equity is None:
        initial_equity = config.INITIAL_EQUITY
    if n_iterations is None:
        n_iterations = config.MONTE_CARLO_ITERATIONS

    pnls = np.array(trade_pnls)
    if len(pnls) < 5:
        return _empty_monte_carlo()

    rng = np.random.RandomState(42)
    max_drawdowns = []
    final_equities = []

    for _ in range(n_iterations):
        shuffled = rng.permutation(pnls)
        equity_curve = initial_equity + np.cumsum(shuffled)
        peak = np.maximum.accumulate(equity_curve)
        dd = (equity_curve - peak) / peak
        max_drawdowns.append(dd.min())
        final_equities.append(equity_curve[-1])

    max_drawdowns = np.array(max_drawdowns)
    final_equities = np.array(final_equities)

    return {
        "mc_p5_max_drawdown": float(np.percentile(max_drawdowns, 5)),
        "mc_p25_max_drawdown": float(np.percentile(max_drawdowns, 25)),
        "mc_median_max_drawdown": float(np.median(max_drawdowns)),
        "mc_p75_max_drawdown": float(np.percentile(max_drawdowns, 75)),
        "mc_p95_max_drawdown": float(np.percentile(max_drawdowns, 95)),
        "mc_mean_final_equity": float(np.mean(final_equities)),
        "mc_p5_final_equity": float(np.percentile(final_equities, 5)),
        "mc_p95_final_equity": float(np.percentile(final_equities, 95)),
        "n_iterations": n_iterations,
    }


def null_hypothesis_test(trade_pnls: list, n_iterations: int = None,
                          block_size: int = None) -> dict:
    """
    Run full pipeline on time-shuffled returns (block bootstrap).
    If a strategy appears profitable on shuffled data, it is overfitting.

    Args:
        trade_pnls: List of trade PnL values
        n_iterations: Number of null simulations
        block_size: Block size for block bootstrap

    Returns:
        dict with null distribution and overfitting assessment
    """
    if n_iterations is None:
        n_iterations = config.BOOTSTRAP_ITERATIONS
    if block_size is None:
        block_size = config.BOOTSTRAP_BLOCK_SIZE

    pnls = np.array(trade_pnls)
    n = len(pnls)

    if n < 10:
        return {"passes_null": True, "null_mean_expectancy": 0, "p_value": 0.5}

    rng = np.random.RandomState(42)
    null_expectancies = []
    null_sharpes = []

    n_blocks = max(1, n // block_size)

    for _ in range(n_iterations):
        # Create time-shuffled series (block bootstrap)
        block_starts = rng.randint(0, max(1, n - block_size + 1), size=n_blocks)
        shuffled = np.concatenate([
            pnls[start:start + block_size] for start in block_starts
        ])[:n]

        # Randomly flip signs to destroy any real signal
        sign_flip = rng.choice([-1, 1], size=len(shuffled))
        null_pnls = shuffled * sign_flip

        null_expectancies.append(null_pnls.mean())
        std = null_pnls.std()
        null_sharpes.append(null_pnls.mean() / std if std > 0 else 0)

    observed_expectancy = pnls.mean()
    null_expectancies = np.array(null_expectancies)

    # p-value: fraction of null samples with expectancy >= observed
    p_value = (null_expectancies >= observed_expectancy).mean()

    return {
        "passes_null": p_value < 0.05,
        "p_value": float(p_value),
        "observed_expectancy": float(observed_expectancy),
        "null_mean_expectancy": float(null_expectancies.mean()),
        "null_std_expectancy": float(null_expectancies.std()),
        "null_p95_expectancy": float(np.percentile(null_expectancies, 95)),
    }


def compute_tail_ratio(trade_pnls: list) -> float:
    """
    Tail ratio: 95th percentile gain / 95th percentile loss.
    Want > 1.0 for positive skew. Flag < 0.8 as negative skew risk.
    """
    pnls = np.array(trade_pnls)
    if len(pnls) < 10:
        return 1.0

    gains = pnls[pnls > 0]
    losses = np.abs(pnls[pnls < 0])

    if len(gains) < 5 or len(losses) < 5:
        return 1.0

    p95_gain = np.percentile(gains, 95)
    p95_loss = np.percentile(losses, 95)

    if p95_loss == 0:
        return float("inf")

    return p95_gain / p95_loss


def compute_recovery_factor(total_pnl: float, max_drawdown: float) -> float:
    """Recovery factor: net profit / max drawdown."""
    if max_drawdown == 0:
        return float("inf") if total_pnl > 0 else 0
    return total_pnl / abs(max_drawdown)


def _empty_bootstrap():
    return {
        "sharpe": {"mean": 0, "p5": 0, "p95": 0},
        "sortino": {"mean": 0, "p5": 0, "p95": 0},
        "expectancy": {"mean": 0, "p5": 0, "p95": 0},
        "profit_factor": {"mean": 0, "p5": 0, "p95": 0},
        "max_drawdown": {"mean": 0, "p5": 0, "p95": 0},
        "bootstrap_lower_expectancy": 0,
    }


def _empty_monte_carlo():
    return {
        "mc_p5_max_drawdown": 0,
        "mc_median_max_drawdown": 0,
        "mc_p95_max_drawdown": 0,
        "mc_mean_final_equity": config.INITIAL_EQUITY,
    }
