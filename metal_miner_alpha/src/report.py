"""
Reporting and dashboard output.

Responsibilities:
- Generate summary statistics tables
- Create visualizations of performance
- Export per-ticker analytics (betas, hedge ratios, disconnect scores)
- Produce actionable alerts for largest disconnects
"""

from pathlib import Path
from typing import Dict, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

from src.backtest import BacktestResults
from src.rolling_model import RollingFactorModel


def write_report(
    results: BacktestResults,
    models: Dict[str, RollingFactorModel],
    signals: pd.DataFrame,
    out_dir: Path,
    hedge_policy: Optional[pd.DataFrame] = None,
) -> None:
    """
    Generate comprehensive report.

    Args:
        results: BacktestResults object
        models: Dictionary of fitted models
        signals: Signals DataFrame
        out_dir: Output directory for reports
        hedge_policy: Optional hedge policy DataFrame
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating reports in {out_dir}")

    # 1. Performance summary
    write_performance_summary(results, out_dir)

    # 2. Per-ticker analytics
    write_ticker_analytics(models, signals, out_dir, hedge_policy)

    # 3. Disconnect alerts
    write_disconnect_alerts(signals, models, out_dir)

    # 4. Visualizations
    create_visualizations(results, out_dir)

    print(f"  ✓ Reports generated")


def write_performance_summary(results: BacktestResults, out_dir: Path) -> None:
    """Write performance summary table."""
    summary = {
        "Total Return": f"{results.total_return:.2%}",
        "Annual Return": f"{results.annual_return:.2%}",
        "Annual Volatility": f"{results.annual_vol:.2%}",
        "Sharpe Ratio": f"{results.sharpe:.2f}",
        "Max Drawdown": f"{results.max_drawdown:.2%}",
        "Win Rate": f"{results.win_rate:.2%}",
        "Avg Daily Turnover": f"{results.avg_turnover:.2%}",
        "Total Costs (bps)": f"{results.total_costs_bps:.0f}",
    }

    df_summary = pd.DataFrame(list(summary.items()), columns=["Metric", "Value"])

    # Save to CSV
    df_summary.to_csv(out_dir / "performance_summary.csv", index=False)

    # Print table
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    print(tabulate(df_summary, headers="keys", tablefmt="grid", showindex=False))


def write_ticker_analytics(
    models: Dict[str, RollingFactorModel],
    signals: pd.DataFrame,
    out_dir: Path,
    hedge_policy: Optional[pd.DataFrame] = None,
) -> None:
    """Write per-ticker analytics table."""
    records = []

    for ticker, model in models.items():
        if model.betas_df is None or len(model.betas_df) == 0:
            continue

        # Latest values
        latest = model.betas_df.iloc[-1]

        # Get latest z-score
        zscore_col = f"{ticker}_zscore"
        if zscore_col in signals.columns:
            latest_z = signals[zscore_col].iloc[-1]
        else:
            latest_z = np.nan

        # Get hedge ratio if available
        if hedge_policy is not None and ticker in hedge_policy.columns:
            latest_hr = hedge_policy[ticker].iloc[-1]
        else:
            latest_hr = 0.0

        # Compute effective beta (simplified: gold only)
        gold_beta = latest.get("gold_beta", np.nan)
        eff_beta = gold_beta * (1 - latest_hr) if not np.isnan(gold_beta) else np.nan

        records.append(
            {
                "ticker": ticker,
                "gold_beta": gold_beta,
                "silver_beta": latest.get("silver_beta", np.nan),
                "market_beta": latest.get("market_beta", np.nan),
                "hedge_ratio": latest_hr,
                "effective_beta": eff_beta,
                "r_squared": latest.get("r_squared", np.nan),
                "latest_zscore": latest_z,
            }
        )

    df_analytics = pd.DataFrame(records)

    # Sort by absolute z-score (largest disconnects first)
    df_analytics["abs_zscore"] = df_analytics["latest_zscore"].abs()
    df_analytics = df_analytics.sort_values("abs_zscore", ascending=False)
    df_analytics = df_analytics.drop(columns=["abs_zscore"])

    # Save
    df_analytics.to_csv(out_dir / "ticker_analytics.csv", index=False)

    print("\n" + "=" * 100)
    print("TICKER ANALYTICS (sorted by disconnect)")
    print("=" * 100)
    print(
        tabulate(
            df_analytics.head(10),
            headers="keys",
            tablefmt="grid",
            showindex=False,
            floatfmt=".3f",
        )
    )


def write_disconnect_alerts(
    signals: pd.DataFrame, models: Dict[str, RollingFactorModel], out_dir: Path
) -> None:
    """Generate alerts for largest disconnects."""
    # Get latest date
    latest_date = signals.index[-1]

    # Extract z-scores for latest date
    tickers = [col.replace("_zscore", "") for col in signals.columns if col.endswith("_zscore")]

    alerts = []

    for ticker in tickers:
        zscore_col = f"{ticker}_zscore"
        if zscore_col not in signals.columns:
            continue

        z = signals.loc[latest_date, zscore_col]

        if abs(z) < 1.5:  # Only alert on significant disconnects
            continue

        # Get beta
        model = models.get(ticker)
        if model is None or model.betas_df is None:
            continue

        latest_betas = model.betas_df.iloc[-1]
        gold_beta = latest_betas.get("gold_beta", np.nan)

        direction = "UNDERVALUED" if z < 0 else "OVERVALUED"

        alerts.append(
            {
                "ticker": ticker,
                "direction": direction,
                "zscore": z,
                "gold_beta": gold_beta,
                "date": latest_date,
            }
        )

    df_alerts = pd.DataFrame(alerts)

    if not df_alerts.empty:
        df_alerts = df_alerts.sort_values("zscore")
        df_alerts.to_csv(out_dir / "disconnect_alerts.csv", index=False)

        print("\n" + "=" * 80)
        print(f"DISCONNECT ALERTS as of {latest_date.date()}")
        print("=" * 80)
        print(
            tabulate(
                df_alerts,
                headers="keys",
                tablefmt="grid",
                showindex=False,
                floatfmt=".3f",
            )
        )


def create_visualizations(results: BacktestResults, out_dir: Path) -> None:
    """Create performance visualizations."""
    sns.set_style("darkgrid")

    # 1. Cumulative PnL
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Cumulative returns
    axes[0, 0].plot(results.cumulative_pnl.index, results.cumulative_pnl.values)
    axes[0, 0].set_title("Cumulative PnL")
    axes[0, 0].set_ylabel("Cumulative Return")
    axes[0, 0].axhline(1.0, color="black", linestyle="--", alpha=0.3)

    # Drawdown
    running_max = results.cumulative_pnl.expanding().max()
    drawdown = (results.cumulative_pnl - running_max) / running_max
    axes[0, 1].fill_between(drawdown.index, 0, drawdown.values, alpha=0.3, color="red")
    axes[0, 1].plot(drawdown.index, drawdown.values, color="red")
    axes[0, 1].set_title("Drawdown")
    axes[0, 1].set_ylabel("Drawdown")

    # Daily returns distribution
    axes[1, 0].hist(results.portfolio_returns.dropna(), bins=50, alpha=0.7, edgecolor="black")
    axes[1, 0].set_title("Daily Returns Distribution")
    axes[1, 0].set_xlabel("Return")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].axvline(0, color="black", linestyle="--", alpha=0.3)

    # Rolling Sharpe
    rolling_ret = results.portfolio_returns.rolling(63).mean() * 252
    rolling_vol = results.portfolio_returns.rolling(63).std() * np.sqrt(252)
    rolling_sharpe = rolling_ret / rolling_vol
    axes[1, 1].plot(rolling_sharpe.index, rolling_sharpe.values)
    axes[1, 1].set_title("Rolling 63-Day Sharpe Ratio")
    axes[1, 1].set_ylabel("Sharpe")
    axes[1, 1].axhline(0, color="black", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "performance_charts.png", dpi=150)
    plt.close()

    print(f"  ✓ Saved performance_charts.png")


def export_time_series(
    results: BacktestResults, signals: pd.DataFrame, out_dir: Path
) -> None:
    """Export time series data for further analysis."""
    # Export portfolio returns
    results.portfolio_returns.to_csv(out_dir / "portfolio_returns.csv", header=True)

    # Export positions
    results.positions.to_csv(out_dir / "positions.csv")

    # Export signals
    signals.to_csv(out_dir / "signals.csv")

    print(f"  ✓ Exported time series data")
