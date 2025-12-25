"""
Factor return matrix builder.

Responsibilities:
- Split prices into universe stocks and factor instruments
- Compute log returns
- Align all on common trading days
- Return separate DataFrames for stock returns and factor returns
"""

from typing import Dict, Tuple
import pandas as pd
import numpy as np


def build_return_matrix(
    prices: pd.DataFrame, cfg: Dict
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build return matrices for stocks and factors.

    Args:
        prices: DataFrame of prices (all tickers)
        cfg: Configuration dictionary

    Returns:
        Tuple of (stock_returns, factor_returns)
        - stock_returns: DataFrame with index=dates, columns=stock_tickers
        - factor_returns: DataFrame with index=dates, columns=factor_names

    Both are log returns, aligned on common dates.
    """
    universe_tickers = cfg["universe"]["tickers"]
    factor_map = cfg["factors"]  # dict: name -> ticker

    # Compute log returns
    returns = np.log(prices / prices.shift(1)).dropna()

    # Split into stocks and factors
    stock_tickers = [t for t in universe_tickers if t in returns.columns]
    factor_tickers = {name: ticker for name, ticker in factor_map.items() if ticker in returns.columns}

    if len(stock_tickers) == 0:
        raise ValueError("No universe stocks found in price data")

    if len(factor_tickers) == 0:
        raise ValueError("No factor instruments found in price data")

    stock_returns = returns[stock_tickers].copy()

    # Build factor returns with readable names
    factor_returns = pd.DataFrame(
        {name: returns[ticker] for name, ticker in factor_tickers.items()},
        index=returns.index,
    )

    # Final alignment (should already be aligned, but explicit is better)
    common_idx = stock_returns.index.intersection(factor_returns.index)
    stock_returns = stock_returns.loc[common_idx]
    factor_returns = factor_returns.loc[common_idx]

    print(f"\nReturn matrix built:")
    print(f"  Stocks: {len(stock_returns.columns)} tickers")
    print(f"  Factors: {list(factor_returns.columns)}")
    print(f"  Date range: {stock_returns.index[0]} to {stock_returns.index[-1]}")
    print(f"  Trading days: {len(stock_returns)}")

    # Check for extreme values (potential data errors)
    extreme_threshold = 0.5  # 50% single-day move
    extremes = (stock_returns.abs() > extreme_threshold).sum()
    if extremes.sum() > 0:
        print(f"\nWarning: Extreme returns detected (>{extreme_threshold:.0%} single day):")
        print(extremes[extremes > 0])

    return stock_returns, factor_returns


def winsorize_returns(returns: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """
    Winsorize returns to reduce impact of outliers.

    Args:
        returns: DataFrame of returns
        lower: Lower percentile (e.g., 0.01 = 1st percentile)
        upper: Upper percentile (e.g., 0.99 = 99th percentile)

    Returns:
        Winsorized returns DataFrame
    """
    returns_w = returns.copy()

    for col in returns_w.columns:
        lower_val = returns_w[col].quantile(lower)
        upper_val = returns_w[col].quantile(upper)
        returns_w[col] = returns_w[col].clip(lower_val, upper_val)

    return returns_w


def compute_rolling_volatility(
    returns: pd.DataFrame, window: int = 63
) -> pd.DataFrame:
    """
    Compute rolling volatility (annualized).

    Args:
        returns: DataFrame of returns
        window: Rolling window in days

    Returns:
        DataFrame of annualized volatilities
    """
    # Standard deviation of returns
    vol = returns.rolling(window).std()

    # Annualize (assuming 252 trading days)
    vol_annual = vol * np.sqrt(252)

    return vol_annual


def compute_rolling_correlation(
    returns: pd.DataFrame, factor: pd.Series, window: int = 63
) -> pd.DataFrame:
    """
    Compute rolling correlation between each stock and a factor.

    Args:
        returns: DataFrame of stock returns
        factor: Series of factor returns
        window: Rolling window in days

    Returns:
        DataFrame of rolling correlations
    """
    corrs = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)

    for col in returns.columns:
        corrs[col] = returns[col].rolling(window).corr(factor)

    return corrs
