"""
Residual-based signal generation.

Responsibilities:
- Compute cumulative residuals over short window
- Standardize into z-scores
- Combine with hedge ratio and effective beta
- Generate actionable "disconnect score" for long/short decisions
"""

from typing import Dict
import pandas as pd
import numpy as np
from src.rolling_model import RollingFactorModel


def build_signals(models: Dict[str, RollingFactorModel], cfg: Dict) -> pd.DataFrame:
    """
    Build trading signals from model residuals.

    Args:
        models: Dictionary of fitted RollingFactorModel instances
        cfg: Configuration dictionary

    Returns:
        DataFrame with index=dates, columns per ticker:
        - {ticker}_residual: raw residual
        - {ticker}_cum_resid: cumulative residual over window
        - {ticker}_zscore: z-score of cumulative residual
        - {ticker}_signal: final signal (-1, 0, +1)
    """
    cum_window = cfg["signals"]["cum_resid_window"]
    zscore_lookback = cfg["signals"]["zscore_lookback"]
    min_z = cfg["signals"]["min_zscore"]
    max_z = cfg["signals"]["max_zscore"]

    print(f"\nBuilding signals...")
    print(f"  Cumulative residual window: {cum_window} days")
    print(f"  Z-score lookback: {zscore_lookback} days")

    # Extract residuals
    from src.rolling_model import extract_residuals

    residuals = extract_residuals(models)

    if residuals.empty:
        raise ValueError("No residuals available from models")

    # Compute cumulative residuals
    cum_residuals = residuals.rolling(cum_window).sum()

    # Compute rolling z-scores
    zscores = pd.DataFrame(index=residuals.index, columns=residuals.columns, dtype=float)

    for col in residuals.columns:
        cum_series = cum_residuals[col]
        rolling_mean = cum_series.rolling(zscore_lookback).mean()
        rolling_std = cum_series.rolling(zscore_lookback).std()

        # Z-score = (current - mean) / std
        zscores[col] = (cum_series - rolling_mean) / rolling_std

    # Replace inf/nan with 0
    zscores = zscores.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Generate signals: -1 (underperformed), 0 (neutral), +1 (outperformed)
    signals = pd.DataFrame(0, index=zscores.index, columns=zscores.columns, dtype=int)

    signals[zscores < min_z] = -1  # Negative z = underperformed = buy signal
    signals[zscores > max_z] = 1  # Positive z = outperformed = sell signal

    print(f"  Signals generated for {len(signals.columns)} tickers")

    # Combine into output DataFrame
    result = pd.DataFrame(index=residuals.index)

    for ticker in residuals.columns:
        result[f"{ticker}_residual"] = residuals[ticker]
        result[f"{ticker}_cum_resid"] = cum_residuals[ticker]
        result[f"{ticker}_zscore"] = zscores[ticker]
        result[f"{ticker}_signal"] = signals[ticker]

    return result


def compute_disconnect_score(
    signals_df: pd.DataFrame,
    betas_df: pd.DataFrame,
    hedge_ratios: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute "disconnect score" that combines residual z-score with effective beta.

    Interpretation:
    - High disconnect score: large negative z-score + high effective beta
      -> stock is cheap relative to its metal exposure
    - Low disconnect score: large positive z-score + high effective beta
      -> stock is expensive relative to its metal exposure

    Args:
        signals_df: DataFrame from build_signals
        betas_df: DataFrame with metal betas (from extract_betas)
        hedge_ratios: DataFrame with hedge ratios per ticker per date

    Returns:
        DataFrame with disconnect scores per ticker
    """
    # Extract tickers
    tickers = [col.replace("_zscore", "") for col in signals_df.columns if col.endswith("_zscore")]

    disconnect = pd.DataFrame(index=signals_df.index)

    for ticker in tickers:
        zscore_col = f"{ticker}_zscore"
        if zscore_col not in signals_df.columns:
            continue

        # Get z-score
        z = signals_df[zscore_col]

        # Get metal betas (simplified: use gold beta as proxy)
        # In production, would compute weighted average of metal exposures
        beta_col = "gold_beta"
        if ticker in betas_df.index.get_level_values("ticker"):
            ticker_betas = betas_df.xs(ticker, level="ticker")
            if beta_col in ticker_betas.columns:
                beta = ticker_betas[beta_col].reindex(z.index).fillna(method="ffill")
            else:
                beta = pd.Series(1.0, index=z.index)
        else:
            beta = pd.Series(1.0, index=z.index)

        # Get hedge ratio
        if ticker in hedge_ratios.columns:
            hr = hedge_ratios[ticker].reindex(z.index).fillna(method="ffill").fillna(0)
        else:
            hr = pd.Series(0.0, index=z.index)

        # Effective beta
        eff_beta = beta * (1 - hr)

        # Disconnect score = -zscore * effective_beta
        # Negative z-score (underperformed) * high beta = high disconnect (buy)
        # Positive z-score (outperformed) * high beta = low disconnect (sell)
        disconnect[ticker] = -z * eff_beta

    return disconnect


def rank_signals(
    signals_df: pd.DataFrame,
    disconnect_scores: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Rank tickers by disconnect score for each date.

    Args:
        signals_df: Signals DataFrame
        disconnect_scores: Disconnect scores per ticker
        top_n: Number of top long/short candidates to return

    Returns:
        DataFrame with columns: date, rank, ticker, zscore, disconnect_score, signal
    """
    records = []

    for date in disconnect_scores.index:
        scores = disconnect_scores.loc[date]
        scores = scores.dropna()

        if len(scores) == 0:
            continue

        # Sort by disconnect score
        ranked = scores.sort_values(ascending=False)

        # Top longs (highest disconnect)
        for i, (ticker, score) in enumerate(ranked.head(top_n).items()):
            zscore_col = f"{ticker}_zscore"
            signal_col = f"{ticker}_signal"

            zscore = signals_df.loc[date, zscore_col] if zscore_col in signals_df.columns else np.nan
            signal = signals_df.loc[date, signal_col] if signal_col in signals_df.columns else 0

            records.append(
                {
                    "date": date,
                    "rank": i + 1,
                    "side": "long",
                    "ticker": ticker,
                    "zscore": zscore,
                    "disconnect_score": score,
                    "signal": signal,
                }
            )

        # Top shorts (lowest disconnect)
        for i, (ticker, score) in enumerate(ranked.tail(top_n).iloc[::-1].items()):
            zscore_col = f"{ticker}_zscore"
            signal_col = f"{ticker}_signal"

            zscore = signals_df.loc[date, zscore_col] if zscore_col in signals_df.columns else np.nan
            signal = signals_df.loc[date, signal_col] if signal_col in signals_df.columns else 0

            records.append(
                {
                    "date": date,
                    "rank": i + 1,
                    "side": "short",
                    "ticker": ticker,
                    "zscore": zscore,
                    "disconnect_score": score,
                    "signal": signal,
                }
            )

    return pd.DataFrame(records)
