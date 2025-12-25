#!/usr/bin/env python3
"""
Main pipeline script for Metal Miner Alpha Framework.

This script orchestrates the entire research pipeline:
1. Load prices and hedge policy
2. Build return matrices
3. Fit rolling factor models
4. Generate signals
5. Run backtest
6. Generate reports

Usage:
    python scripts/run_pipeline.py
"""

import sys
from pathlib import Path

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from src.ingest import load_prices
from src.hedges import load_hedge_policy, expand_hedge_policy
from src.factors import build_return_matrix
from src.rolling_model import fit_rolling_models, extract_betas, extract_residuals
from src.signals import build_signals
from src.backtest import run_long_short
from src.report import write_report


def main() -> None:
    """Run the complete research pipeline."""
    print("=" * 80)
    print("METAL MINER ALPHA FRAMEWORK - Production Research Pipeline")
    print("=" * 80)

    # Load configuration
    config_path = ROOT / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    print(f"\nLoaded configuration from {config_path}")

    # 1. Load price data
    print("\n" + "-" * 80)
    print("STEP 1: Loading price data")
    print("-" * 80)
    prices = load_prices(cfg, cache_dir=ROOT / "data" / "cache")

    # 2. Load hedge policy
    print("\n" + "-" * 80)
    print("STEP 2: Loading hedge policy")
    print("-" * 80)
    hedge_policy_raw = load_hedge_policy(ROOT / "data" / "hedge_policy.csv")

    # 3. Build return matrices
    print("\n" + "-" * 80)
    print("STEP 3: Building return matrices")
    print("-" * 80)
    stock_returns, factor_returns = build_return_matrix(prices, cfg)

    # Expand hedge policy to daily
    hedge_policy = expand_hedge_policy(hedge_policy_raw, stock_returns.index)

    # 4. Fit rolling models
    print("\n" + "-" * 80)
    print("STEP 4: Fitting rolling factor models")
    print("-" * 80)
    models = fit_rolling_models(stock_returns, factor_returns, cfg, hedge_policy)

    # 5. Generate signals
    print("\n" + "-" * 80)
    print("STEP 5: Generating signals")
    print("-" * 80)
    signals = build_signals(models, cfg)

    # 6. Run backtest
    print("\n" + "-" * 80)
    print("STEP 6: Running backtest")
    print("-" * 80)
    results = run_long_short(stock_returns, signals, cfg)

    # 7. Generate reports
    print("\n" + "-" * 80)
    print("STEP 7: Generating reports")
    print("-" * 80)
    write_report(results, models, signals, ROOT / "reports", hedge_policy)

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\nReports available in: {ROOT / 'reports'}")
    print("\nKey files:")
    print("  - performance_summary.csv: Overall backtest statistics")
    print("  - ticker_analytics.csv: Per-ticker betas, hedge ratios, z-scores")
    print("  - disconnect_alerts.csv: Current largest disconnects")
    print("  - performance_charts.png: Visualization of returns and drawdowns")


if __name__ == "__main__":
    main()
