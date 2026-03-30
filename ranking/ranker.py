"""
Stage 2 ranking: Pareto ranking on 4 dimensions + tiebreakers.
Archetype diversity cap enforcement.
"""
import pandas as pd
import numpy as np
import logging
import config
from validation.statistics import compute_tail_ratio, compute_recovery_factor

logger = logging.getLogger(__name__)


def rank_strategies(results: list) -> list:
    """
    Rank strategies using Pareto ranking on 4 dimensions,
    then apply tiebreakers and diversity cap.

    Args:
        results: List of filtered strategy result dicts

    Returns:
        Sorted list with rank and ranking metadata
    """
    if not results:
        return []

    # Extract ranking dimensions
    records = []
    for r in results:
        sid = r.get("strategy_id", 0)
        metrics = r.get("aggregate_metrics", {})
        bootstrap = r.get("bootstrap", {})
        oos_trades = r.get("oos_trades", [])

        # Skip controls for ranking (but keep them for comparison)
        if sid in config.CONTROL_STRATEGIES:
            r["rank"] = 999
            r["pareto_front"] = False
            records.append(r)
            continue

        # Sortino (with sample size penalty)
        sortino = metrics.get("sortino", 0)
        total_trades = metrics.get("total_trades", 0)
        if total_trades < config.SAMPLE_SIZE_PENALTY_THRESHOLD:
            sortino *= (1 - config.SAMPLE_SIZE_PENALTY_FACTOR)

        # Calmar
        calmar = metrics.get("calmar", 0)

        # Bootstrap 5th percentile expectancy
        bootstrap_5th = bootstrap.get("bootstrap_lower_expectancy", 0)

        # DD stability
        dd_stability = metrics.get("dd_stability", float("inf"))

        # Tiebreaker metrics
        pnls = [t.get("pnl", 0) for t in oos_trades] if oos_trades else []
        tail_ratio = compute_tail_ratio(pnls) if pnls else 1.0
        recovery_factor = compute_recovery_factor(
            metrics.get("total_pnl", 0),
            metrics.get("max_drawdown", -1)
        )
        max_consec_losses = metrics.get("max_consecutive_losses", 0)

        r["ranking_data"] = {
            "sortino": sortino,
            "calmar": calmar,
            "bootstrap_5th": bootstrap_5th,
            "dd_stability": dd_stability,
            "tail_ratio": tail_ratio,
            "recovery_factor": recovery_factor,
            "max_consecutive_losses": max_consec_losses,
            "total_trades": total_trades,
        }

        # Warnings
        if calmar < config.MIN_CALMAR_RATIO:
            r.setdefault("warnings", []).append(
                f"Calmar ratio {calmar:.2f} < {config.MIN_CALMAR_RATIO}"
            )
        if tail_ratio < config.TAIL_RATIO_WARNING_THRESHOLD:
            r.setdefault("warnings", []).append(
                f"Tail ratio {tail_ratio:.2f} < {config.TAIL_RATIO_WARNING_THRESHOLD} (negative skew risk)"
            )

        records.append(r)

    # Pareto ranking
    non_controls = [r for r in records if r.get("strategy_id", 0) not in config.CONTROL_STRATEGIES]
    _assign_pareto_ranks(non_controls)

    # Sort by rank, then tiebreakers
    non_controls.sort(key=lambda r: (
        r.get("pareto_rank", 999),
        -r.get("ranking_data", {}).get("recovery_factor", 0),
        -r.get("ranking_data", {}).get("tail_ratio", 0),
        r.get("ranking_data", {}).get("max_consecutive_losses", 999),
        -r.get("ranking_data", {}).get("total_trades", 0),
    ))

    # Assign final ranks
    for i, r in enumerate(non_controls):
        r["rank"] = i + 1

    # Apply diversity cap
    final = _apply_diversity_cap(non_controls)

    # Add controls back
    controls = [r for r in records if r.get("strategy_id", 0) in config.CONTROL_STRATEGIES]
    final.extend(controls)

    return final


def _assign_pareto_ranks(results):
    """
    Pareto ranking on 4 dimensions:
    1. Sortino (higher is better)
    2. Calmar (higher is better)
    3. Bootstrap 5th percentile expectancy (higher is better)
    4. DD stability (lower is better)
    """
    n = len(results)
    if n == 0:
        return

    # Extract dimension arrays
    dims = np.zeros((n, 4))
    for i, r in enumerate(results):
        rd = r.get("ranking_data", {})
        dims[i, 0] = rd.get("sortino", 0)
        dims[i, 1] = rd.get("calmar", 0)
        dims[i, 2] = rd.get("bootstrap_5th", 0)
        dims[i, 3] = -rd.get("dd_stability", 0)  # negate so higher is better

    # Assign Pareto fronts
    remaining = set(range(n))
    front = 0

    while remaining:
        front += 1
        current_front = []

        for i in remaining:
            dominated = False
            for j in remaining:
                if i == j:
                    continue
                # j dominates i if j is >= in all dims and > in at least one
                if (all(dims[j, k] >= dims[i, k] for k in range(4)) and
                    any(dims[j, k] > dims[i, k] for k in range(4))):
                    dominated = True
                    break

            if not dominated:
                current_front.append(i)

        for i in current_front:
            results[i]["pareto_rank"] = front
            results[i]["pareto_front"] = (front == 1)
            remaining.discard(i)


def _apply_diversity_cap(ranked: list) -> list:
    """
    Enforce archetype diversity cap.
    Max 2 strategies from the same family in final shortlist.
    """
    family_counts = {}
    final = []
    demoted = []

    for r in ranked:
        sid = r.get("strategy_id", 0)
        family = config.get_family(sid)
        count = family_counts.get(family, 0)

        if count < config.ARCHETYPE_DIVERSITY_CAP:
            family_counts[family] = count + 1
            r["diversity_passed"] = True
            final.append(r)
        else:
            r["diversity_passed"] = False
            r["diversity_note"] = f"Exceeds {config.ARCHETYPE_DIVERSITY_CAP} cap for {family}"
            demoted.append(r)

    # Limit to max deployment strategies
    shortlist = final[:config.MAX_DEPLOYMENT_STRATEGIES]
    remaining = final[config.MAX_DEPLOYMENT_STRATEGIES:] + demoted

    for r in shortlist:
        r["shortlisted"] = True
    for r in remaining:
        r["shortlisted"] = False

    return shortlist + remaining
