# Forex Strategy Tournament — Backtesting System

A rigorous forex backtesting and strategy selection system that tests 15 strategy archetypes (+ 3 controls) across 18 currency pairs and 3 timeframes, validates through walk-forward analysis, ranks using statistically sound methods, and produces deployment-ready configs.

## Quick Start

```bash
pip install backtesting pandas numpy scipy matplotlib ta pytz
python backtest_runner.py
```

By default runs in `DEV_ONLY=True` mode with synthetic data. To use real market data:

1. Set environment variables:
   ```bash
   export OANDA_API_KEY="your-api-key"
   export OANDA_ACCOUNT_ID="your-account-id"
   ```
2. Set `DEV_ONLY = False` in `config.py`

## Architecture

- **18 strategies** across 9 archetype families
- **11-step pipeline**: hypothesis registration → data fetch → validation → walk-forward → statistics → filtering → ranking → portfolio simulation → holdout → stress tests → deployment config
- **backtesting.py** for single-pair signal generation; custom code for portfolio simulation, walk-forward engine, and cross-pair strategies

## Project Structure

```
├── config.py                    # All parameters, pairs, thresholds
├── hypothesis_registry.py       # Pre-registered hypotheses, config hashing
├── backtest_runner.py           # Main orchestrator
├── data/                        # OANDA fetcher, validator, normalizer
├── execution/                   # Spread, slippage, swap, fill models
├── regime/                      # ADX/ATR regime detection & filtering
├── strategies/                  # 18 strategy implementations
├── validation/                  # Walk-forward, DSR, bootstrap, Monte Carlo
├── ranking/                     # Pareto ranking, sensitivity analysis
├── portfolio/                   # Multi-strategy simulator, exposure calc
├── sizing/                      # Position sizing, pip value calc
└── output/                      # Reports, plots, deployment config
```
