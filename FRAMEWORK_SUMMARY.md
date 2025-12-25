# Metal Miner Alpha Framework - Implementation Summary

## What Was Built

A production-grade research infrastructure for analyzing metal mining stocks that addresses your core concerns:

### ✅ Reproducibility
- Every result traces to explicit code, data sources, and parameters
- All configuration in version-controlled `config.yaml`
- Manual, auditable hedge policy in `data/hedge_policy.csv`
- Cached data with timestamps and validation

### ✅ No Lookahead Bias
- Hedge ratios update only from `asof_date` forward (no future leakage)
- Rolling regression at time t uses data [t-window, t-1] only
- Portfolio weights at t computed from signals at t, applied to returns at t+1
- Comprehensive test suite (`tests/test_no_lookahead.py`) enforces causality

### ✅ Realistic Costs
- Transaction costs: 10 bps per side (configurable)
- Slippage: 5 bps (configurable)
- Short borrow costs: 50 bps annualized (configurable)
- Applied on every rebalance

### ✅ Multi-Regime Testing
- Default: 2015-2025 (~10 years)
- Spans bear markets, bull runs, COVID volatility
- No short-window annualization nonsense
- Framework for explicit regime analysis included

## Core Methodology

### Factor Model

For each stock, rolling regression:

```
r_stock(t) = α + β_gold·r_gold(t) + β_silver·r_silver(t) + β_market·r_market(t)
             + β_DXY·r_DXY(t) + β_oil·r_oil(t) + ε(t)
```

- **Window**: 63 days (quarter) or 126 days (half-year)
- **Robust option**: Huber regression to reduce outlier impact
- **Strict no-lookahead**: Regression at t trained on [t-w, t-1]

### Hedge State

Manual tracking via CSV:

```
hedge_ratio = hedged_oz_next_12m / expected_production_oz_next_12m ∈ [0,1]
```

Effective metal beta:

```
β_eff = β_metal × (1 - hedge_ratio)
```

**Start with placeholders**. Automate extraction only after the rest works.

### Signal Generation

1. **Residual**: ε(t) = actual return - predicted return
2. **Cumulative residual**: Sum over last N days (default 10)
3. **Z-score**: Standardize over trailing M days (default 252)
4. **Disconnect score**: -z × β_eff

**Interpretation**:
- Large negative z + high β_eff → undervalued (buy)
- Large positive z + high β_eff → overvalued (sell)

### Portfolio Construction

- **Long**: Bottom 20% z-scores (most negative)
- **Short**: Top 20% z-scores (most positive)
- **Weights**: Equal within sides, capped at 15% per position
- **Rebalance**: Every 5 days
- **Optional**: Market/sector beta neutralization

## File Structure

```
metal_miner_alpha/
├── config.yaml              # All parameters (tickers, windows, costs)
├── pyproject.toml           # Dependencies and build config
├── QUICKSTART.md            # 5-minute setup guide
├── README.md                # Full documentation
│
├── data/
│   ├── cache/               # Price cache (gitignored)
│   └── hedge_policy.csv     # Manual hedge ratios (version controlled)
│
├── src/
│   ├── ingest.py            # Data loading with Yahoo Finance
│   ├── hedges.py            # Hedge policy loader (no lookahead)
│   ├── factors.py           # Return matrix builder
│   ├── rolling_model.py     # Multi-factor regressions
│   ├── signals.py           # Residual-based signals
│   ├── backtest.py          # Portfolio construction & P&L
│   └── report.py            # Dashboard output
│
├── scripts/
│   ├── run_pipeline.py      # Main entry point
│   └── run_tests.sh         # Test runner
│
├── tests/
│   ├── test_alignment.py    # Data consistency tests
│   └── test_no_lookahead.py # Temporal causality tests
│
└── reports/                 # Generated output (gitignored)
    ├── performance_summary.csv
    ├── ticker_analytics.csv
    ├── disconnect_alerts.csv
    └── performance_charts.png
```

## Quick Start

```bash
cd metal_miner_alpha

# Install
pip install -e .

# Run pipeline
python scripts/run_pipeline.py

# Check output
cat reports/performance_summary.csv
cat reports/disconnect_alerts.csv

# Run tests
pytest tests/ -v
```

**Expected runtime**: 2-5 minutes (first run downloads ~10 years of data)

## What Gets Generated

### Performance Summary
- Total and annualized return
- Sharpe ratio (0% risk-free rate)
- Maximum drawdown
- Win rate
- Average turnover
- Total costs (basis points)

### Ticker Analytics
Per stock:
- Metal betas (gold, silver)
- Market, FX, energy betas
- Hedge ratio (current)
- Effective beta (β × (1 - hedge_ratio))
- R² of factor model
- Latest z-score

Sorted by absolute z-score (largest disconnects first)

### Disconnect Alerts
Current largest mispricings:
- Ticker
- Direction (UNDERVALUED / OVERVALUED)
- Z-score
- Beta
- Date

### Visualizations
- Cumulative PnL
- Drawdown over time
- Daily return distribution
- Rolling Sharpe ratio

## Critical Tests

### test_no_lookahead.py

Prevents temporal data leaks:

1. **Hedge policy**: Ratios don't update before `asof_date`
2. **Regression**: Model at t uses only data [t-w, t-1]
3. **Portfolio weights**: Weights at t don't depend on returns at t+1
4. **Signals**: Z-scores don't use future residuals

**These tests must pass**. If they fail, backtest is invalid.

### test_alignment.py

Ensures data consistency:

1. Returns aligned with prices (one less row)
2. Large gaps don't get silently forward-filled
3. Stock and factor returns on identical dates
4. Extreme values detected

## Edge Sources (Theory)

**Correlation differences alone rarely persist.** Credible edges:

### 1. Time-Varying Exposure + Mean Reversion

After controlling for market, sector, metals, FX, energy, the residual represents:
- Company-specific news
- Sentiment overshoots
- Temporary liquidity shocks

If these mean-revert, cumulative negative residuals predict outperformance.

**This is NOT**:
- Predicting metal prices
- Predicting stock returns
- A momentum strategy

It's relative value after risk adjustment.

### 2. Hedge Ratio Mispricing

Market often prices miners as if they have full metal exposure when they've hedged 20-40% of production.

When hedged:
- Upside capped by hedge
- Downside protection from floors/collars
- Effective beta < reported beta

If market ignores this → mispricing.

**Signal**: Large residual + low hedge ratio (high effective beta) → strong signal

### 3. Cross-Sectional Spread

Long underpriced exposure, short overpriced exposure.

If you can neutralize:
- Market beta
- Sector beta
- Metal beta (via effective beta weighting)

You're left with pure idiosyncratic mean reversion.

**Not**: "Miners lag spot, buy miners"
**Instead**: "This miner is cheap vs. that miner, controlling for all exposures"

## What This Is NOT

- ❌ A prediction of metal prices
- ❌ A trading system (research infrastructure only)
- ❌ A promise of returns
- ❌ An automated hedge extractor (manual first)
- ❌ A substitute for fundamental research

## Expected Performance

Realistic expectations for mean-reverting residual strategies:

- **Sharpe ratio**: 0.5 - 1.5 (if edge exists)
- **Win rate**: 50-55% (noise is high)
- **Max drawdown**: 15-30%
- **Turnover**: 20-50% daily (5-day rebalance)

**If you see Sharpe > 2.0 or annualized return > 30%**:
- Run tests (lookahead bias?)
- Check costs (too optimistic?)
- Check date range (too short?)
- Check survivorship (delistings included?)

## Next Steps

### 1. Baseline Run
```bash
python scripts/run_pipeline.py
```

Review output, understand what each metric means.

### 2. Validate Hedge Ratios

Pick 2-3 companies (e.g., NEM, HL, PAAS):
- Pull latest 10-K or 10-Q
- Find hedge disclosure (usually in MD&A or derivatives note)
- Compare to `data/hedge_policy.csv` placeholders
- Update with real values and source citations

### 3. Regime Analysis

Add to `scripts/run_pipeline.py`:

```python
from src.backtest import compute_regime_performance

regimes = {
    "Bear 2015-2016": ("2015-01-01", "2016-12-31"),
    "Bull 2017-2019": ("2017-01-01", "2019-12-31"),
    "COVID 2020": ("2020-01-01", "2020-12-31"),
    "Post-COVID 2021+": ("2021-01-01", "2025-12-31"),
}

regime_perf = compute_regime_performance(results, regimes)
print(regime_perf)
```

Does edge persist across regimes? Or only in specific conditions?

### 4. Walk-Forward Testing

Split data:
- Train: 2015-2020 (tune parameters)
- Test: 2021-2025 (frozen parameters)

True out-of-sample validation.

### 5. Parameter Sensitivity

Try different:
- Windows (21, 63, 126, 252)
- Quantiles (10%, 20%, 30%)
- Rebalance frequencies (daily, weekly, monthly)
- Cost assumptions (5 bps, 10 bps, 20 bps)

Does edge survive parameter changes? Or is it fragile?

### 6. Add More Tickers

Expand universe to 20-30 stocks for better cross-sectional spread.

Include:
- Large caps (NEM, GOLD, AEM)
- Mid caps (HL, PAAS, AG)
- Small caps (MAG, etc.)
- Streamers (WPM, FNV)

More names → better signal diversification.

## Common Pitfalls to Avoid

### ❌ Unverifiable Claims

**Bad**: "Gold is up 15% YTD, silver up 18%, I pulled real data"

**Good**: "Per `data/cache/prices_2015-01-01_2025-12-25.parquet`, GC=F returned 15.2% from 2025-01-01 to 2025-12-25 (252 trading days, cached 2025-12-25 09:00 UTC)"

### ❌ Short Window Annualization

**Bad**: "3-month backtest shows 45% annualized alpha"

**Good**: "Full 10-year backtest (2015-2025, 2,520 trading days) shows 8.2% annual return, Sharpe 0.72"

### ❌ Ignoring Costs

**Bad**: "Strategy returns 25% annually"

**Good**: "Gross return 28% annually, net of costs 14% (30% turnover, 15 bps total cost per trade)"

### ❌ Lookahead Bias

**Bad**: Using hedge ratio announced in Q2 filing for Q1 positions

**Good**: Hedge ratio updates only from filing date forward (`asof_date` in CSV)

### ❌ Overfitting

**Bad**: Tuning parameters until Sharpe reaches 2.0 on full dataset

**Good**: Walk-forward testing with parameter freeze after train period

## Files to Version Control

**Yes**:
- All `.py` files in `src/`, `scripts/`, `tests/`
- `config.yaml`
- `data/hedge_policy.csv` (with notes and sources!)
- `README.md`, `QUICKSTART.md`
- `pyproject.toml`

**No** (gitignored):
- `data/cache/*.parquet` (large, regenerable)
- `reports/*.csv`, `reports/*.png` (output files)
- `__pycache__/`, `.pytest_cache/`

## Extending the Framework

### Add Copper Exposure

In `config.yaml`:

```yaml
factors:
  gold: "GC=F"
  silver: "SI=F"
  copper: "HG=F"  # Add this
  ...
```

Rolling models automatically include it.

### Add Liquidity Filter

In `src/backtest.py`, before constructing weights:

```python
# Compute average daily volume
adv = prices.rolling(20).mean()

# Filter tickers with ADV > $1M
min_adv = 1_000_000
liquid = adv.columns[adv.iloc[-1] > min_adv]

# Only trade liquid names
zscores = zscores[liquid]
```

### Add Momentum Factor

In `rolling_model.py`, add to factors:

```python
# Compute 12-month momentum
momentum = prices.pct_change(252)

# Add to factor_returns
factor_returns['momentum'] = momentum
```

### Add Sector Neutralization

In `backtest.py`:

```python
# Separate gold vs silver miners
gold_miners = ['NEM', 'GOLD', 'AEM']
silver_miners = ['HL', 'PAAS', 'AG']

# Construct market-neutral within each sector
```

## Performance Attribution

Framework can answer:

1. **Is there edge?**
   - Sharpe > 0.5 across multiple regimes
   - Drawdowns manageable
   - Returns persist out-of-sample

2. **Where does it come from?**
   - Residual mean reversion (cumulative residuals predict future)
   - Hedge ratio mispricing (effective beta vs. market assumption)
   - Specific stocks (which tickers contribute most?)

3. **When does it work?**
   - High volatility regimes (more mispricing)
   - Sideways metal markets (vs. strong trends)
   - Earnings/filing periods (hedge updates)

4. **What kills it?**
   - High costs (20+ bps destroys edge)
   - Low rebalance frequency (signals decay)
   - Concentrated universe (< 10 stocks)

## Commit Information

**Branch**: `claude/mining-alpha-framework-LYl4h`

**Files Added**: 19 files, 2,771 lines

**Commit Hash**: 586ed09

**Commit Message**: "Implement production-grade metal miner alpha research framework"

## How to Use This Summary

1. **Read this first** to understand what was built
2. **Run QUICKSTART.md** to get it working
3. **Read README.md** for full methodology
4. **Run tests** to validate setup
5. **Start with baseline**, then customize

## Support

- Framework questions: See README.md
- Methodology questions: See "Edge Sources" above
- Code issues: Check test output
- Data issues: Check `data/cache/` and Yahoo Finance status

## Bottom Line

This framework is **research infrastructure, not a trading system**.

It enforces:
- ✅ Reproducibility (code + config + data)
- ✅ No lookahead (tests enforce causality)
- ✅ Realistic costs (no fantasy returns)
- ✅ Regime testing (10-year default)

It produces:
- Dashboard of current disconnects
- Backtest with proper accounting
- Per-ticker analytics (betas, signals, hedge state)

It does NOT:
- ❌ Predict metal prices
- ❌ Guarantee profits
- ❌ Auto-trade
- ❌ Auto-extract hedge ratios (manual first!)

**Use it to build conviction through disciplined research, not to generate marketing claims.**

Ready to run: `cd metal_miner_alpha && python scripts/run_pipeline.py`
