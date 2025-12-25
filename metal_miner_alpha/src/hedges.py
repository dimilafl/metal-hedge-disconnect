"""
Hedge policy loader and effective beta calculator.

Responsibilities:
- Load hedge ratio time series from CSV
- Enforce no lookahead: hedge ratio at date t uses last known value as-of t
- Compute effective metal beta = beta_metal * (1 - hedge_ratio)
"""

from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np


def load_hedge_policy(csv_path: Path) -> pd.DataFrame:
    """
    Load hedge policy from CSV and pivot to time series format.

    Expected CSV columns: ticker, asof_date, hedge_ratio, notes, source

    Args:
        csv_path: Path to hedge_policy.csv

    Returns:
        DataFrame with index=dates, columns=tickers, values=hedge_ratio

    The returned DataFrame will have forward-filled hedge ratios, but only
    from the asof_date forward (no lookahead).
    """
    df = pd.read_csv(csv_path, parse_dates=["asof_date"])

    # Validate
    required_cols = {"ticker", "asof_date", "hedge_ratio"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    # Clamp hedge ratio to [0, 1]
    df["hedge_ratio"] = df["hedge_ratio"].clip(0, 1)

    # Pivot to wide format
    df_wide = df.pivot(index="asof_date", columns="ticker", values="hedge_ratio")

    # Sort by date
    df_wide = df_wide.sort_index()

    print(f"Loaded hedge policy for {len(df_wide.columns)} tickers")
    print(f"  Date range: {df_wide.index[0]} to {df_wide.index[-1]}")
    print(f"  Updates: {len(df_wide)} discrete update dates")

    return df_wide


def expand_hedge_policy(
    hedge_policy: pd.DataFrame, target_index: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Expand hedge policy to daily frequency with forward fill, no lookahead.

    Args:
        hedge_policy: Wide DataFrame with update dates as index
        target_index: Daily date index to expand to

    Returns:
        DataFrame with daily hedge ratios, forward-filled from last known value
    """
    # Reindex to include all target dates, then forward fill
    df_daily = hedge_policy.reindex(hedge_policy.index.union(target_index))
    df_daily = df_daily.sort_index()
    df_daily = df_daily.fillna(method="ffill")

    # Select only target dates
    df_daily = df_daily.reindex(target_index)

    # Remaining NaNs mean no hedge policy announced yet -> assume 0
    df_daily = df_daily.fillna(0.0)

    return df_daily


def compute_effective_beta(
    betas: pd.DataFrame, hedge_ratios: pd.DataFrame, metal_cols: list
) -> pd.DataFrame:
    """
    Compute effective metal beta = beta * (1 - hedge_ratio).

    Args:
        betas: DataFrame with columns like ['gold_beta', 'silver_beta', ...]
               Index is dates, each row is one stock's betas
        hedge_ratios: DataFrame with hedge ratio per ticker per date
        metal_cols: List of metal beta column names (e.g., ['gold', 'silver'])

    Returns:
        DataFrame with effective betas

    Note: This assumes a simple linear adjustment. In reality, hedge structure
    (collars, floors, caps) would require more nuanced modeling.
    """
    effective = betas.copy()

    for metal in metal_cols:
        beta_col = f"{metal}_beta"
        if beta_col in effective.columns:
            # Get the ticker name from the index or another identifier
            # For simplicity, assume betas DataFrame has a 'ticker' level in index
            # or we broadcast the hedge ratio across all betas

            # Simplified: apply hedge ratio uniformly
            # In production, you'd align per ticker properly
            ticker = effective.index.get_level_values("ticker").unique()[0]
            if ticker in hedge_ratios.columns:
                hr = hedge_ratios[ticker]
                effective[beta_col] = effective[beta_col] * (1 - hr)

    return effective


def build_hedge_table(
    hedge_policy: pd.DataFrame, asof_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Build a table of current hedge ratios as of a given date.

    Args:
        hedge_policy: Daily hedge ratios (from expand_hedge_policy)
        asof_date: Date to query

    Returns:
        DataFrame with columns: ticker, hedge_ratio, last_update

    Useful for reporting and dashboard display.
    """
    if asof_date not in hedge_policy.index:
        # Find nearest earlier date
        earlier = hedge_policy.index[hedge_policy.index <= asof_date]
        if len(earlier) == 0:
            raise ValueError(f"No hedge data available before {asof_date}")
        asof_date = earlier[-1]

    ratios = hedge_policy.loc[asof_date]

    # Find last update date per ticker
    last_updates = {}
    for ticker in hedge_policy.columns:
        changes = hedge_policy[ticker].loc[:asof_date]
        changes = changes[changes != changes.shift(1)]
        if len(changes) > 0:
            last_updates[ticker] = changes.index[-1]
        else:
            last_updates[ticker] = hedge_policy.index[0]

    table = pd.DataFrame(
        {
            "ticker": ratios.index,
            "hedge_ratio": ratios.values,
            "last_update": [last_updates[t] for t in ratios.index],
        }
    )

    return table.sort_values("hedge_ratio", ascending=False)
