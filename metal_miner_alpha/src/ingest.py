"""
Data ingestion module with caching.

Responsibilities:
- Fetch price data from Yahoo Finance
- Cache to disk with configurable expiry
- Align all series on common trading days
- Return clean DataFrame with no lookahead
"""

from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import yfinance as yf


def load_prices(cfg: Dict, cache_dir: Path) -> pd.DataFrame:
    """
    Load and align price data for all tickers.

    Args:
        cfg: Configuration dictionary
        cache_dir: Directory for price cache

    Returns:
        DataFrame with columns = tickers, index = dates, values = adjusted close

    Raises:
        ValueError: If insufficient data is available
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Collect all tickers
    all_tickers = cfg["universe"]["tickers"] + list(cfg["factors"].values())

    start = cfg["data"].get("start_date", "2015-01-01")
    end = cfg["data"].get("end_date") or datetime.now().strftime("%Y-%m-%d")
    cache_days = cfg["data"].get("cache_days", 1)

    cache_file = cache_dir / f"prices_{start}_{end}.parquet"

    # Check cache
    if cache_file.exists():
        cache_age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
        if cache_age < timedelta(days=cache_days):
            print(f"Loading cached prices from {cache_file}")
            return pd.read_parquet(cache_file)

    # Fetch fresh data
    print(f"Fetching prices for {len(all_tickers)} tickers from {start} to {end}")

    prices = {}
    failed = []

    for ticker in all_tickers:
        try:
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if df.empty or len(df) < 100:
                failed.append(ticker)
                continue

            # Use Close for adjusted close
            prices[ticker] = df["Close"]
            print(f"  ✓ {ticker}: {len(df)} days")

        except Exception as e:
            print(f"  ✗ {ticker}: {e}")
            failed.append(ticker)

    if failed:
        print(f"\nWarning: Failed to fetch {len(failed)} tickers: {failed}")

    if len(prices) < 5:
        raise ValueError("Insufficient data: need at least 5 tickers")

    # Align on common dates
    df_prices = pd.DataFrame(prices)
    df_prices = df_prices.dropna(how="all")  # Drop days with no data

    # Forward fill small gaps (max 5 days), then drop remaining NaNs
    df_prices = df_prices.fillna(method="ffill", limit=5)

    # Report missingness before dropping
    missing_pct = df_prices.isna().sum() / len(df_prices) * 100
    if (missing_pct > 10).any():
        print("\nWarning: High missingness detected:")
        print(missing_pct[missing_pct > 10])

    # Drop columns with >20% missing data
    df_prices = df_prices.loc[:, missing_pct <= 20]

    # Drop rows with any remaining NaN
    df_prices = df_prices.dropna()

    print(f"\nFinal dataset: {len(df_prices)} days × {len(df_prices.columns)} tickers")
    print(f"Date range: {df_prices.index[0]} to {df_prices.index[-1]}")

    # Cache
    df_prices.to_parquet(cache_file)
    print(f"Cached to {cache_file}")

    return df_prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log returns from prices.

    Args:
        prices: DataFrame of prices

    Returns:
        DataFrame of log returns, aligned (first row is NaN and dropped)
    """
    import numpy as np

    returns = np.log(prices / prices.shift(1))
    return returns.dropna()


def align_series(*series: pd.Series) -> List[pd.Series]:
    """
    Align multiple series on common index.

    Args:
        *series: Variable number of pandas Series

    Returns:
        List of aligned Series
    """
    if not series:
        return []

    # Find common index
    common_idx = series[0].index
    for s in series[1:]:
        common_idx = common_idx.intersection(s.index)

    # Reindex all
    return [s.reindex(common_idx) for s in series]
