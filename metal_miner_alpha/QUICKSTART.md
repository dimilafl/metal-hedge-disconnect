# Quick Start Guide

Get the Metal Miner Alpha Framework running in 5 minutes.

## Installation

```bash
# Navigate to the framework directory
cd metal_miner_alpha

# Install dependencies
pip install -e .

# Or with dev dependencies for testing
pip install -e ".[dev]"
```

## First Run

The framework comes pre-configured with sensible defaults. Just run:

```bash
python scripts/run_pipeline.py
```

This will:
1. Download ~10 years of price data for 9 mining stocks and 7 factor instruments
2. Compute rolling factor exposures (betas)
3. Generate mean-reversion signals
4. Backtest a long/short portfolio
5. Output reports to `reports/`

**Expected runtime**: 2-5 minutes (first run downloads data)

## Check Output

```bash
ls -lh reports/
```

You should see:
- `performance_summary.csv` - Overall backtest statistics
- `ticker_analytics.csv` - Per-ticker betas, hedge ratios, signals
- `disconnect_alerts.csv` - Current trading opportunities
- `performance_charts.png` - Visualizations

View the performance summary:

```bash
cat reports/performance_summary.csv
```

## Run Tests

Verify the framework is working correctly:

```bash
bash scripts/run_tests.sh
```

Or directly:

```bash
pytest tests/ -v
```

**Critical tests**:
- `test_no_lookahead.py` - Ensures no future data leakage
- `test_alignment.py` - Ensures data consistency

These tests **must pass** for valid results.

## Customize

### Change Universe

Edit `config.yaml`:

```yaml
universe:
  tickers:
    - NEM     # Keep these
    - GOLD
    - YOUR_TICKER  # Add your own
```

### Adjust Parameters

In `config.yaml`:

```yaml
model:
  windows: [63, 126]  # Try [21, 63] for shorter windows
  robust: true        # Set false for OLS instead of Huber

signals:
  cum_resid_window: 10   # Try 5 or 20
  zscore_lookback: 252   # Try 126 for half-year

portfolio:
  long_quantile: 0.2  # Bottom 20% (try 0.1 for top 10%)
  short_quantile: 0.8 # Top 20% (try 0.9 for top 10%)
  rebalance_days: 5   # Try 1 (daily) or 20 (monthly)

costs:
  bps_per_side: 10  # Transaction cost (try 5 or 20)
```

Then re-run:

```bash
python scripts/run_pipeline.py
```

### Update Hedge Ratios

Edit `data/hedge_policy.csv`:

```csv
ticker,asof_date,hedge_ratio,notes,source
NEM,2024-01-01,0.05,Updated from Q4 filing,10-Q page 23
```

**Important**: Only add rows when you have verified hedge info from company filings.

## Next Steps

1. **Read the full README.md** - Understand methodology and design decisions
2. **Validate hedge ratios** - Check against recent company filings
3. **Run regime analysis** - See performance across different market conditions
4. **Experiment with signals** - Try different windows and thresholds

## Common First-Run Issues

### "No module named 'src'"

Make sure you're running from the `metal_miner_alpha/` directory:

```bash
cd metal_miner_alpha
python scripts/run_pipeline.py
```

### "Failed to fetch ticker X"

- Yahoo Finance may be temporarily down
- Ticker may be delisted (check symbol)
- Try again in a few minutes

### "Insufficient data"

- Check your internet connection
- Verify ticker symbols are correct
- Try a shorter date range in config.yaml

## Support

- Issues with the framework: Check README.md troubleshooting section
- Questions about methodology: See README.md methodology section
- Bugs: Review test output and error messages

## What's Happening Under the Hood

1. **Data Ingestion** (`src/ingest.py`)
   - Fetches adjusted close prices from Yahoo Finance
   - Caches to disk (default: 1 day validity)
   - Aligns all series on common trading days

2. **Factor Models** (`src/rolling_model.py`)
   - Rolling regression: stock return ~ gold + silver + market + DXY + oil
   - Window: 63 days (quarter) by default
   - Robust regression (Huber) to reduce outlier impact

3. **Signal Generation** (`src/signals.py`)
   - Extract residuals (actual - predicted return)
   - Cumulate over 10 days
   - Z-score standardization over 252 days
   - Adjust by effective beta (accounting for hedges)

4. **Backtesting** (`src/backtest.py`)
   - Long bottom 20% z-scores, short top 20%
   - Equal weight within sides (capped at 15% per position)
   - Rebalance every 5 days
   - Apply transaction costs, slippage, borrow costs

5. **Reporting** (`src/report.py`)
   - Summary statistics
   - Per-ticker analytics
   - Alerts for largest disconnects
   - Performance visualizations

## Performance Baseline

On default settings (2015-2025, 9 tickers), you might see:

- **Sharpe ratio**: 0.3 - 1.0 (depends on regime)
- **Max drawdown**: 20-35%
- **Avg turnover**: 30-40% daily
- **Total costs**: 300-600 bps over full period

**These are research results, not trading promises.**

If your results are wildly different (Sharpe > 2, drawdown < 5%), check for:
- Lookahead bias (run tests!)
- Cost assumptions too optimistic
- Date range too short (annualizing 3 months = nonsense)

## Ready to Go Deeper?

Read the full **README.md** for:
- Theoretical foundation (what creates edge)
- Detailed methodology (math and code)
- Design decisions (why things are built this way)
- Extension guide (regime analysis, walk-forward testing)
- Performance expectations (what's realistic)

**Happy researching!**
