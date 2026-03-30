"""
Correlation filter: prevent opening correlated positions simultaneously.
"""
import pandas as pd
import numpy as np
import config


def calculate_pair_correlation(pair1: str, pair2: str, data: dict,
                                 lookback: int = None) -> float:
    """
    Calculate return correlation between two pairs over trailing period.

    Args:
        pair1, pair2: Currency pair names
        data: Dict of {(pair, tf): DataFrame} or {pair: DataFrame}
        lookback: Number of bars for correlation calculation

    Returns:
        Pearson correlation coefficient
    """
    if lookback is None:
        lookback = config.CORRELATION_LOOKBACK_BARS

    df1 = _get_pair_data(pair1, data)
    df2 = _get_pair_data(pair2, data)

    if df1 is None or df2 is None:
        return 0.0

    # Align on common index
    common = df1.index.intersection(df2.index)
    if len(common) < lookback:
        return 0.0

    recent = common[-lookback:]

    returns1 = df1.loc[recent, "Close"].pct_change().dropna()
    returns2 = df2.loc[recent, "Close"].pct_change().dropna()

    # Align after pct_change
    common_ret = returns1.index.intersection(returns2.index)
    if len(common_ret) < 20:
        return 0.0

    corr = returns1.loc[common_ret].corr(returns2.loc[common_ret])
    return corr if not np.isnan(corr) else 0.0


def get_correlated_pairs(new_pair: str, existing_pairs: list,
                          data: dict, threshold: float = None) -> list:
    """
    Find existing positions that are highly correlated with a new pair.

    Returns list of position keys that exceed the correlation threshold.
    """
    if threshold is None:
        threshold = config.CORRELATION_THRESHOLD

    correlated = []
    for existing in existing_pairs:
        # Extract pair name from position key
        pair = existing.split("_", 1)[-1] if "_" in existing else existing
        # Try to extract just the pair portion
        for p in config.ALL_PAIRS:
            if p in existing:
                pair = p
                break

        corr = calculate_pair_correlation(new_pair, pair, data)
        if abs(corr) > threshold:
            correlated.append(existing)

    return correlated


def build_correlation_matrix(data: dict, pairs: list = None,
                               lookback: int = None) -> pd.DataFrame:
    """
    Build correlation matrix for all pairs.
    Used for portfolio analysis and visualization.
    """
    if pairs is None:
        pairs = config.ALL_PAIRS
    if lookback is None:
        lookback = config.CORRELATION_LOOKBACK_BARS

    n = len(pairs)
    matrix = np.zeros((n, n))

    for i in range(n):
        matrix[i, i] = 1.0
        for j in range(i + 1, n):
            corr = calculate_pair_correlation(pairs[i], pairs[j], data, lookback)
            matrix[i, j] = corr
            matrix[j, i] = corr

    return pd.DataFrame(matrix, index=pairs, columns=pairs)


def _get_pair_data(pair: str, data: dict) -> pd.DataFrame:
    """Extract DataFrame for a pair from various data dict formats."""
    # Try (pair, tf) format
    for key, df in data.items():
        if isinstance(key, tuple) and key[0] == pair:
            return df
    # Try direct pair format
    if pair in data:
        return data[pair]
    return None
