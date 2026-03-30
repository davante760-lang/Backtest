"""
Pre-registered hypothesis management.
Config hashing, experiment logging, and reproducibility tracking.
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import config


class HypothesisRegistry:
    """
    Manages pre-registered hypotheses and experiment tracking.
    Ensures no post-hoc rationalization by hashing configs before runs.
    """

    REGISTRY_DIR = Path(config.RESULTS_DIR) / "experiment_registry"

    def __init__(self):
        self.REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    def register_hypothesis(self) -> dict:
        """
        Create and save a pre-registered hypothesis config.
        Returns the registration record with SHA-256 hash.
        """
        hypothesis = {
            "strategy_families": config.STRATEGY_FAMILIES,
            "parameter_grids": config.PARAMETER_GRIDS,
            "acceptance_criteria": {
                "hf": {
                    "min_trades": config.HF_MIN_TOTAL_TRADES,
                    "min_fold_trades": config.HF_MIN_FOLD_TRADES,
                    "min_pf": config.HF_MIN_PROFIT_FACTOR,
                    "max_dd": config.HF_MAX_DRAWDOWN,
                },
                "lf": {
                    "min_months": config.LF_MIN_TRACK_RECORD_MONTHS,
                    "min_rebalances": config.LF_MIN_REBALANCE_PERIODS,
                    "min_pf": config.LF_MIN_PROFIT_FACTOR,
                    "max_dd": config.LF_MAX_DRAWDOWN,
                },
            },
            "ranking_methodology": {
                "pareto_dimensions": [
                    "sortino", "calmar", "bootstrap_5th_expectancy", "dd_stability"
                ],
                "tiebreakers": [
                    "recovery_factor", "tail_ratio", "max_consecutive_losses", "trade_count"
                ],
            },
            "walk_forward": {
                "train_months": config.WF_TRAIN_MONTHS,
                "test_months": config.WF_TEST_MONTHS,
            },
            "holdout_fraction": config.HOLDOUT_FRACTION,
            "exit_variants": config.EXIT_VARIANTS,
            "max_param_combos_per_family": config.MAX_PARAM_COMBOS_PER_FAMILY,
        }

        config_hash = config.compute_config_hash()

        record = {
            "hypothesis": hypothesis,
            "config_hash": config_hash,
            "registered_at": datetime.utcnow().isoformat(),
            "git_commit": self._get_git_commit(),
        }

        # Save
        path = self.REGISTRY_DIR / f"hypothesis_{config_hash[:12]}.json"
        with open(path, "w") as f:
            json.dump(record, f, indent=2, default=str)

        return record

    def verify_config(self, expected_hash: str) -> bool:
        """Verify current config matches the pre-registered hash."""
        current_hash = config.compute_config_hash()
        return current_hash == expected_hash

    def log_experiment(self, config_hash: str, run_data: dict):
        """Log an experiment run linked to a config hash."""
        run_record = {
            "config_hash": config_hash,
            "config_verified": self.verify_config(config_hash),
            "run_timestamp": datetime.utcnow().isoformat(),
            "git_commit": self._get_git_commit(),
            "random_seed": run_data.get("random_seed", 42),
            "data_snapshot": run_data.get("data_snapshot", {}),
            "results_summary": run_data.get("results_summary", {}),
        }

        run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = self.REGISTRY_DIR / f"run_{run_id}.json"
        with open(path, "w") as f:
            json.dump(run_record, f, indent=2, default=str)

        return run_record

    def get_data_snapshot(self, data: dict) -> dict:
        """Create metadata snapshot of data used in a run."""
        snapshot = {}
        for key, df in data.items():
            pair = key[0] if isinstance(key, tuple) else key
            tf = key[1] if isinstance(key, tuple) else "unknown"
            snapshot[f"{pair}_{tf}"] = {
                "rows": len(df),
                "date_range": (
                    str(df.index.min()) if len(df) > 0 else None,
                    str(df.index.max()) if len(df) > 0 else None,
                ),
                "source": df["source"].iloc[0] if "source" in df.columns and len(df) > 0 else "unknown",
            }
        return snapshot

    def _compute_hash(self, data: dict) -> str:
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()

    def _get_git_commit(self) -> str:
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5
            )
            return result.stdout.strip() if result.returncode == 0 else "not_a_git_repo"
        except Exception:
            return "unknown"
