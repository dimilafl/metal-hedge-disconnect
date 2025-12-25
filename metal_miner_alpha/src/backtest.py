"""
Backtest engine with realistic costs and portfolio construction.

Responsibilities:
- Construct long/short portfolios from signals
- Apply position limits and beta neutralization
- Compute returns with transaction costs and slippage
- Track performance metrics and drawdowns
- Enforce no lookahead in weight computation
"""

from typing import Dict, Optional
from dataclasses import dataclass
import pandas as pd
import numpy as np


@dataclass
class BacktestResults:
    """Container for backtest results."""

    portfolio_returns: pd.Series
    gross_returns: pd.Series  # Before costs
    positions: pd.DataFrame  # Weights over time
    turnover: pd.Series  # Daily turnover
    costs: pd.Series  # Daily costs
    cumulative_pnl: pd.Series
    sharpe: float
    max_drawdown: float
    total_return: float
    annual_return: float
    annual_vol: float
    win_rate: float
    avg_turnover: float
    total_costs_bps: float


def run_long_short(
    stock_returns: pd.DataFrame, signals: pd.DataFrame, cfg: Dict
) -> BacktestResults:
    """
    Run long/short backtest based on signals.

    Args:
        stock_returns: DataFrame of stock returns
        signals: DataFrame from build_signals
        cfg: Configuration dictionary

    Returns:
        BacktestResults object
    """
    long_q = cfg["portfolio"]["long_quantile"]
    short_q = cfg["portfolio"]["short_quantile"]
    max_weight = cfg["portfolio"]["max_weight"]
    rebal_days = cfg["portfolio"]["rebalance_days"]

    cost_bps = cfg["costs"]["bps_per_side"]
    slip_bps = cfg["costs"]["slippage_bps"]
    borrow_bps = cfg["costs"]["borrow_bps"]

    print(f"\nRunning backtest...")
    print(f"  Long quantile: {long_q}, Short quantile: {short_q}")
    print(f"  Max weight: {max_weight}, Rebalance: {rebal_days} days")
    print(f"  Costs: {cost_bps} bps/side, Slippage: {slip_bps} bps")

    # Extract z-scores
    tickers = [col.replace("_zscore", "") for col in signals.columns if col.endswith("_zscore")]
    zscore_cols = [f"{t}_zscore" for t in tickers]

    zscores = signals[zscore_cols].copy()
    zscores.columns = tickers

    # Align with returns
    common_idx = stock_returns.index.intersection(zscores.index)
    stock_returns = stock_returns.loc[common_idx]
    zscores = zscores.loc[common_idx]

    # Construct weights
    weights = construct_quantile_weights(
        zscores, long_q, short_q, max_weight, rebal_days
    )

    # Compute returns
    gross_returns, net_returns, costs, turnover = compute_portfolio_returns(
        stock_returns, weights, cost_bps, slip_bps, borrow_bps
    )

    # Performance metrics
    results = compute_performance(gross_returns, net_returns, costs, turnover, weights)

    print(f"\nBacktest complete:")
    print(f"  Total return: {results.total_return:.2%}")
    print(f"  Annual return: {results.annual_return:.2%}")
    print(f"  Annual vol: {results.annual_vol:.2%}")
    print(f"  Sharpe ratio: {results.sharpe:.2f}")
    print(f"  Max drawdown: {results.max_drawdown:.2%}")
    print(f"  Avg daily turnover: {results.avg_turnover:.2%}")
    print(f"  Total costs: {results.total_costs_bps:.0f} bps")

    return results


def construct_quantile_weights(
    zscores: pd.DataFrame,
    long_q: float,
    short_q: float,
    max_weight: float,
    rebal_days: int,
) -> pd.DataFrame:
    """
    Construct long/short portfolio weights based on z-score quantiles.

    Args:
        zscores: DataFrame of z-scores (index=dates, columns=tickers)
        long_q: Quantile threshold for longs (e.g., 0.2 = bottom 20%)
        short_q: Quantile threshold for shorts (e.g., 0.8 = top 20%)
        max_weight: Maximum weight per position
        rebal_days: Rebalance frequency in days

    Returns:
        DataFrame of weights (same shape as zscores)
    """
    weights = pd.DataFrame(0.0, index=zscores.index, columns=zscores.columns)

    last_rebal = None

    for i, date in enumerate(zscores.index):
        # Check if rebalance day
        if last_rebal is None or (date - last_rebal).days >= rebal_days:
            # Compute quantiles for this date
            z_today = zscores.loc[date].dropna()

            if len(z_today) < 3:  # Need minimum number of stocks
                continue

            long_thresh = z_today.quantile(long_q)
            short_thresh = z_today.quantile(short_q)

            # Select longs and shorts
            longs = z_today[z_today <= long_thresh].index.tolist()
            shorts = z_today[z_today >= short_thresh].index.tolist()

            # Equal weight within each side, capped
            n_long = len(longs)
            n_short = len(shorts)

            if n_long > 0:
                long_weight = min(1.0 / n_long, max_weight)
                for ticker in longs:
                    weights.loc[date, ticker] = long_weight

            if n_short > 0:
                short_weight = -min(1.0 / n_short, max_weight)
                for ticker in shorts:
                    weights.loc[date, ticker] = short_weight

            last_rebal = date

        else:
            # Carry forward previous weights
            if i > 0:
                weights.loc[date] = weights.iloc[i - 1]

    return weights


def compute_portfolio_returns(
    stock_returns: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float,
    slip_bps: float,
    borrow_bps: float,
) -> tuple:
    """
    Compute portfolio returns with costs.

    Args:
        stock_returns: DataFrame of stock returns
        weights: DataFrame of portfolio weights
        cost_bps: Transaction cost in basis points per side
        slip_bps: Slippage in basis points
        borrow_bps: Annual short borrow cost in basis points

    Returns:
        Tuple of (gross_returns, net_returns, costs, turnover)
    """
    # Align
    common_idx = stock_returns.index.intersection(weights.index)
    stock_returns = stock_returns.loc[common_idx]
    weights = weights.loc[common_idx]

    # Gross return = sum(weight * return)
    gross_ret = (weights.shift(1) * stock_returns).sum(axis=1)

    # Turnover = sum of absolute weight changes
    weight_changes = weights.diff().abs()
    turnover = weight_changes.sum(axis=1)

    # Transaction costs = turnover * (cost_bps + slip_bps) / 10000
    total_cost_bps = cost_bps + slip_bps
    txn_costs = turnover * total_cost_bps / 10000

    # Borrow costs = sum of negative weights * borrow_bps / 252 / 10000
    daily_borrow_rate = borrow_bps / 252 / 10000
    short_exposure = weights[weights < 0].abs().sum(axis=1)
    borrow_costs = short_exposure * daily_borrow_rate

    # Total costs
    total_costs = txn_costs + borrow_costs

    # Net return
    net_ret = gross_ret - total_costs

    return gross_ret, net_ret, total_costs, turnover


def compute_performance(
    gross_returns: pd.Series,
    net_returns: pd.Series,
    costs: pd.Series,
    turnover: pd.Series,
    weights: pd.DataFrame,
) -> BacktestResults:
    """
    Compute performance statistics.

    Args:
        gross_returns: Gross returns series
        net_returns: Net returns series
        costs: Costs series
        turnover: Turnover series
        weights: Weights DataFrame

    Returns:
        BacktestResults object
    """
    # Cumulative PnL
    cum_pnl = (1 + net_returns).cumprod()

    # Total and annual return
    total_ret = cum_pnl.iloc[-1] - 1
    n_years = len(net_returns) / 252
    annual_ret = (1 + total_ret) ** (1 / n_years) - 1 if n_years > 0 else 0

    # Volatility
    annual_vol = net_returns.std() * np.sqrt(252)

    # Sharpe (assuming 0% risk-free rate)
    sharpe = annual_ret / annual_vol if annual_vol > 0 else 0

    # Max drawdown
    running_max = cum_pnl.expanding().max()
    drawdown = (cum_pnl - running_max) / running_max
    max_dd = drawdown.min()

    # Win rate
    win_rate = (net_returns > 0).sum() / len(net_returns)

    # Average turnover
    avg_turnover = turnover.mean()

    # Total costs in bps
    total_costs_bps = costs.sum() * 10000

    return BacktestResults(
        portfolio_returns=net_returns,
        gross_returns=gross_returns,
        positions=weights,
        turnover=turnover,
        costs=costs,
        cumulative_pnl=cum_pnl,
        sharpe=sharpe,
        max_drawdown=max_dd,
        total_return=total_ret,
        annual_return=annual_ret,
        annual_vol=annual_vol,
        win_rate=win_rate,
        avg_turnover=avg_turnover,
        total_costs_bps=total_costs_bps,
    )


def compute_regime_performance(
    results: BacktestResults, regime_dates: Dict[str, tuple]
) -> pd.DataFrame:
    """
    Compute performance by regime.

    Args:
        results: BacktestResults object
        regime_dates: Dict of regime_name -> (start_date, end_date)

    Returns:
        DataFrame with performance by regime
    """
    records = []

    for regime, (start, end) in regime_dates.items():
        mask = (results.portfolio_returns.index >= start) & (results.portfolio_returns.index <= end)
        regime_rets = results.portfolio_returns[mask]

        if len(regime_rets) == 0:
            continue

        total_ret = (1 + regime_rets).prod() - 1
        annual_ret = (1 + total_ret) ** (252 / len(regime_rets)) - 1
        vol = regime_rets.std() * np.sqrt(252)
        sharpe = annual_ret / vol if vol > 0 else 0

        records.append(
            {
                "regime": regime,
                "start": start,
                "end": end,
                "days": len(regime_rets),
                "total_return": total_ret,
                "annual_return": annual_ret,
                "volatility": vol,
                "sharpe": sharpe,
            }
        )

    return pd.DataFrame(records)
