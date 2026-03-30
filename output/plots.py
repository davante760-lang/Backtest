"""
Visualization: equity curves, exposure heatmaps, calibration plots.
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import logging
import config

logger = logging.getLogger(__name__)


def plot_equity_curve(equity_curve: list, title: str = "Equity Curve",
                       is_oos_split: int = None, holdout_split: int = None,
                       output_path: str = None):
    """
    Plot equity curve with optional IS/OOS/holdout shading.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    x = range(len(equity_curve))
    ax.plot(x, equity_curve, linewidth=1.5, color="steelblue")

    if is_oos_split:
        ax.axvspan(0, is_oos_split, alpha=0.1, color="blue", label="In-Sample")
        ax.axvspan(is_oos_split, holdout_split or len(equity_curve),
                   alpha=0.1, color="green", label="Out-of-Sample")
    if holdout_split:
        ax.axvspan(holdout_split, len(equity_curve),
                   alpha=0.1, color="orange", label="Holdout")

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Equity ($)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Equity curve saved to {output_path}")

    plt.close(fig)


def plot_exposure_heatmap(exposure_df: pd.DataFrame, title: str = "Currency Exposure",
                           output_path: str = None):
    """Plot currency exposure heatmap over time."""
    if exposure_df.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 8))

    currencies = [c for c in exposure_df.columns if c != "time"]
    data = exposure_df[currencies].values.T

    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", interpolation="nearest")

    ax.set_yticks(range(len(currencies)))
    ax.set_yticklabels(currencies)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Time")

    plt.colorbar(im, ax=ax, label="Net Exposure (positions)")
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Exposure heatmap saved to {output_path}")

    plt.close(fig)


def plot_drawdown(equity_curve: list, title: str = "Drawdown",
                   output_path: str = None):
    """Plot drawdown chart."""
    eq = pd.Series(equity_curve)
    peak = eq.cummax()
    dd = (eq - peak) / peak

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(range(len(dd)), dd.values, 0, alpha=0.5, color="red")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def plot_monte_carlo(mc_equity_paths: list, title: str = "Monte Carlo Simulation",
                      output_path: str = None):
    """Plot Monte Carlo equity paths with confidence bands."""
    if not mc_equity_paths:
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    paths = np.array(mc_equity_paths)
    p5 = np.percentile(paths, 5, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    median = np.median(paths, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p95 = np.percentile(paths, 95, axis=0)

    x = range(paths.shape[1])
    ax.fill_between(x, p5, p95, alpha=0.15, color="steelblue", label="5th-95th pctl")
    ax.fill_between(x, p25, p75, alpha=0.3, color="steelblue", label="25th-75th pctl")
    ax.plot(x, median, linewidth=2, color="steelblue", label="Median")

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Equity ($)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def plot_slippage_sensitivity(sensitivity_df: pd.DataFrame,
                                output_path: str = None):
    """Plot slippage sensitivity matrix."""
    if sensitivity_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Sortino by slippage
    for sid in sensitivity_df["strategy_id"].unique():
        sdf = sensitivity_df[sensitivity_df["strategy_id"] == sid]
        name = sdf.iloc[0]["strategy_name"]
        axes[0].plot(sdf["slippage_pips"], sdf["sortino"],
                     marker="o", label=name[:20])

    axes[0].set_xlabel("Slippage (pips)")
    axes[0].set_ylabel("Sortino")
    axes[0].set_title("Sortino vs Slippage")
    axes[0].legend(fontsize=7, loc="best")
    axes[0].grid(True, alpha=0.3)

    # Profit factor by slippage
    for sid in sensitivity_df["strategy_id"].unique():
        sdf = sensitivity_df[sensitivity_df["strategy_id"] == sid]
        name = sdf.iloc[0]["strategy_name"]
        pf = sdf["profit_factor"].clip(upper=5)  # cap for visualization
        axes[1].plot(sdf["slippage_pips"], pf, marker="o", label=name[:20])

    axes[1].set_xlabel("Slippage (pips)")
    axes[1].set_ylabel("Profit Factor")
    axes[1].set_title("Profit Factor vs Slippage")
    axes[1].axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=7, loc="best")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def plot_parameter_stability(param_stability: list, param_names: list,
                               title: str = "Parameter Stability",
                               output_path: str = None):
    """Plot how optimal parameters change across walk-forward folds."""
    if not param_stability:
        return

    df = pd.DataFrame(param_stability)

    n_params = len(param_names)
    fig, axes = plt.subplots(n_params, 1, figsize=(12, 3 * n_params))

    if n_params == 1:
        axes = [axes]

    for ax, param in zip(axes, param_names):
        if param in df.columns:
            ax.plot(df[param], marker="o")
            ax.set_ylabel(param)
            ax.set_xlabel("Fold")
            ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
