# Metal Miner Alpha Framework

Production-grade research infrastructure for analyzing metal mining stocks with explicit hedge ratio tracking and rigorous backtesting.

## Philosophy

This framework treats "alpha" as **unproven until validated**. It is built for:

- **Reproducibility**: Every result traces to explicit code, data sources, and parameters
- **No lookahead**: Strict temporal causality enforced by code and tests
- **Realistic costs**: Transaction costs, slippage, and borrow fees included
- **Regime testing**: Designed for multi-year, multi-regime validation

## What This Framework Does

1. **Tracks hedge ratios as explicit state** - Mining companies hedge future production, reducing effective metal exposure
2. **Computes time-varying factor exposures** - Rolling regressions estimate beta to gold, silver, market, FX, energy
3. **Identifies mispricings** - Residuals after controlling for exposures reveal over/undervaluation
4. **Generates actionable signals** - Z-scores of cumulative residuals, adjusted for effective beta
5. **Backtests rigorously** - Long/short portfolios with costs, drawdowns, regime analysis

## What Creates Edge (Theory)

**Correlation differences alone rarely persist.** Credible edges come from:

1. **Time-varying exposure + mean reversion**
   - Idiosyncratic residuals after controlling for market, sector, metal, FX, energy
   - Mean reversion in mispricing, not in metal prices themselves

2. **Hedge ratio as state variable**
   - Market often prices miners as if unhedged when they are not (or vice versa)
   - Effective beta = β_metal × (1 - hedge_ratio) captures this

3. **Cross-sectional relative value**
   - Long underpriced exposure, short overpriced exposure
   - Neutralize market and metal beta where possible

**If the strategy reduces to "miners lag spot metal, so buy"**, it becomes a leveraged macro bet with worse drawdowns.

## Repository Structure

```
metal_miner_alpha/
├── config.yaml              # All parameters: tickers, factors, windows, costs
├── data/
│   ├── cache/               # Cached price data
│   └── hedge_policy.csv     # Manual, auditable hedge ratio updates
├── src/
│   ├── ingest.py            # Data loading with caching
│   ├── hedges.py            # Hedge policy loader (no lookahead)
│   ├── factors.py           # Return matrix builder
│   ├── rolling_model.py     # Rolling factor regressions
│   ├── signals.py           # Residual-based signal generation
│   ├── backtest.py          # Portfolio construction and P&L
│   └── report.py            # Dashboard-style output
├── scripts/
│   └── run_pipeline.py      # Main entry point
├── tests/
│   ├── test_alignment.py    # Data consistency tests
│   └── test_no_lookahead.py # Temporal causality tests
└── reports/                 # Generated output
```

## Quick Start

### 1. Installation

```bash
cd metal_miner_alpha
pip install -e .
```

Or with development dependencies:

```bash
pip install -e ".[dev]"
```

### 2. Configure

Edit `config.yaml`:
- **universe.tickers**: Stocks to analyze
- **factors**: Metal, market, FX, energy instruments
- **model.windows**: Rolling regression windows (e.g., [63, 126])
- **costs**: Transaction costs, slippage, borrow rates

### 3. Update Hedge Policy

Edit `data/hedge_policy.csv`:
- Add rows when hedge ratios change
- `asof_date`: Date disclosed (not effective date if different)
- `hedge_ratio`: Clipped to [0, 1]
- `notes` and `source`: For audit trail

**Start with placeholders**. Don't spend weeks parsing filings before the rest works.

### 4. Run Pipeline

```bash
python scripts/run_pipeline.py
```

This will:
1. Fetch prices (cached)
2. Load hedge policy
3. Compute returns
4. Fit rolling models
5. Generate signals
6. Run backtest
7. Output reports to `reports/`

### 5. Review Output

Key files in `reports/`:

- **performance_summary.csv**: Sharpe, drawdown, costs, turnover
- **ticker_analytics.csv**: Per-ticker betas, hedge ratios, z-scores
- **disconnect_alerts.csv**: Largest current mispricings
- **performance_charts.png**: Cumulative return, drawdown, distribution

## Methodology

### Data

Daily close-to-close log returns, aligned on trading days:

- **Equities**: Miners and streamers (universe tickers)
- **Metals**: Gold (GC=F), Silver (SI=F)
- **Market**: SPY (S&P 500)
- **Sector**: GDX (gold miners), SIL (silver miners)
- **Macro**: DXY (USD index), CL=F (WTI crude oil)

Default date range: 2015-01-01 to present (~10 years, multiple regimes)

### Rolling Factor Model

For each stock, at each date $t$:

$$
r_i(t) = \alpha_i + \beta_{\text{gold}} r_{\text{gold}}(t) + \beta_{\text{silver}} r_{\text{silver}}(t) + \beta_{\text{market}} r_{\text{market}}(t) + \beta_{\text{DXY}} r_{\text{DXY}}(t) + \beta_{\text{oil}} r_{\text{oil}}(t) + \varepsilon_i(t)
$$

- **Window**: 63 days (quarter) or 126 days (half-year)
- **Robust regression**: Huber estimator (optional) to reduce outlier impact
- **Strict no-lookahead**: Regression at $t$ uses data $[t - w, t-1]$ only

### Hedge Ratio

Manual input, updated only on disclosure:

$$
\text{hedge\_ratio} = \frac{\text{hedged\_oz\_next\_12m}}{\text{expected\_production\_oz\_next\_12m}} \in [0, 1]
$$

Also track (future work):
- Instrument type (forward, collar, put spread)
- Average floor/cap prices
- Tenor buckets (0-12m, 12-24m, 24m+)

### Effective Beta

$$
\beta_{\text{eff}} = \beta_{\text{metal}} \times (1 - \text{hedge\_ratio})
$$

Simplified first-order approximation. Hedging reduces upside participation.

### Signal Generation

1. **Residual**: $\varepsilon_i(t)$ from rolling model
2. **Cumulative residual**: Sum over last $N$ days (default 10)
3. **Z-score**: Standardize cumulative residual over trailing $M$ days (default 252)

$$
z_i(t) = \frac{\sum_{k=0}^{N-1} \varepsilon_i(t-k) - \mu}{\sigma}
$$

4. **Disconnect score**: $-z_i(t) \times \beta_{\text{eff}}$

**Interpretation**:
- Large negative $z$ + high effective beta → **undervalued** (buy)
- Large positive $z$ + high effective beta → **overvalued** (sell)

### Portfolio Construction

Long/short quantile-based:

- Long: Bottom 20% z-scores (most negative)
- Short: Top 20% z-scores (most positive)
- Equal weight within each side (capped at max_weight)
- Rebalance every 5 days

Optional:
- Market beta neutralization
- Sector beta neutralization

### Costs

- **Transaction cost**: 10 bps per side (configurable)
- **Slippage**: 5 bps (configurable)
- **Borrow cost**: 50 bps annualized for short positions (configurable)

Applied on every rebalance.

### Performance Metrics

- Total and annualized return
- Sharpe ratio (0% risk-free rate)
- Maximum drawdown
- Win rate
- Average daily turnover
- Total costs (basis points)

## Critical Design Decisions

### 1. No Lookahead Enforcement

**Code-level**:
- `hedge_policy.csv` uses `asof_date`; forward-fill only from that date
- Rolling regression at $t$ trains on $[t-w, t-1]$, predicts at $t$
- Portfolio weights at $t$ computed from signals at $t$, applied to returns at $t+1$

**Test-level**:
- `tests/test_no_lookahead.py` validates temporal causality
- Fails if hedge ratios leak, regressions peek, or weights use future info

### 2. Reproducibility

Every output traces to:
- **Exact tickers**: In `config.yaml`
- **Exact date range**: Logged in output
- **Exact parameters**: Windows, costs, quantiles in `config.yaml`
- **Exact hedge policy**: Version-controlled CSV

No "I pulled real data" claims without code + commit hash.

### 3. Regime Testing

Default 10-year backtest spans:
- Gold bear market (2015-2016)
- Bull run (2016-2020)
- COVID volatility (2020)
- Post-COVID regime (2021-2025)

Add `compute_regime_performance()` in `backtest.py` for explicit regime splits.

### 4. Hedge Ratios: Manual First

**Don't automate hedge extraction yet**. Reasons:

- Filings are inconsistent (quarterly vs annual, oz vs $, different tenor breakdowns)
- Parsing errors silently corrupt the signal
- Manual table forces you to understand the data

Automate only after:
1. Core pipeline works
2. You've manually tagged 20+ filings
3. Patterns are clear enough for robust parsing

## What This Framework Does NOT Do

- **Predict metal prices** - No macro forecasting
- **Predict individual stock returns** - Only relative value after risk adjustment
- **Guarantee profits** - This is research infrastructure, not a trading system
- **Auto-update hedge ratios** - Manual only (by design)

## Extending the Framework

### Add More Factors

In `config.yaml`:

```yaml
factors:
  gold: "GC=F"
  silver: "SI=F"
  copper: "HG=F"  # Add copper
  market: "SPY"
  ...
```

Rolling models will automatically include new factors.

### Add Regime Analysis

In `scripts/run_pipeline.py`, after backtest:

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

### Add Walk-Forward Testing

Split data into train/test periods:

```python
train_end = "2020-12-31"
test_start = "2021-01-01"

# Tune parameters on train_period
# Test on test_period with frozen parameters
```

### Add Liquidity Filters

In `src/backtest.py`, before constructing weights:

```python
# Filter out low-liquidity stocks
adv = compute_avg_daily_volume(prices, window=20)
liquid_tickers = adv[adv > min_adv].index
```

## Testing

Run all tests:

```bash
pytest tests/ -v
```

Critical tests:

1. **test_no_lookahead.py**: Prevents temporal data leaks
2. **test_alignment.py**: Ensures data consistency

**These tests must pass**. If they fail, the backtest is invalid.

## Common Issues

### "No data available for ticker X"

- Check ticker symbol (Yahoo Finance format)
- Check date range (some tickers delisted)
- Check internet connection (yfinance needs live access)

### "Insufficient data: need at least 5 tickers"

- Expand universe or shorten date range
- Some tickers may have been delisted in your window

### "High missingness detected"

- Normal for some tickers with thin trading
- Framework drops tickers with >20% missing data
- Adjust threshold in `ingest.py` if needed

### "Extreme returns detected"

- Normal for mining stocks (high volatility)
- Check for stock splits, dividends (should be auto-adjusted)
- Consider winsorization in `factors.py`

## Performance Expectations

**This is a research framework, not a promise of returns.**

Typical results for mean-reverting residual strategies:

- **Sharpe ratio**: 0.5 - 1.5 (if edge exists)
- **Win rate**: 50-55% (long reversion is noisy)
- **Drawdown**: 15-30% (equity long/short)
- **Turnover**: 20-50% daily (rebalance every 5 days)

**If you see Sharpe > 2.0 or annualized return > 30%**:
- Check for lookahead bias (run tests)
- Check for survivorship bias (are delistings included?)
- Check cost assumptions (too low?)
- Shorter time window can inflate metrics (annualizing 3 months → nonsense)

## Next Steps

1. **Run the pipeline** - Get baseline results
2. **Validate hedge ratios** - Check against recent filings for 2-3 companies
3. **Regime analysis** - Does edge persist across bull/bear markets?
4. **Walk-forward test** - Tune on early period, test on late period
5. **Refine signals** - Try different windows, thresholds, neutralizations
6. **Add more tickers** - Expand universe for better cross-sectional spread

## Contributing

This is a research tool. Improve it by:

- Adding more comprehensive tests
- Improving hedge ratio extraction (after manual process works)
- Adding regime detection logic
- Improving visualization and reporting
- Documenting edge cases and failure modes

## License

MIT License - Use at your own risk. This is research code, not investment advice.

## References

- **Factor models**: Fama-French, Carhart momentum
- **Mean reversion**: Jegadeesh & Titman (1993)
- **Hedge ratio impact**: Mining company investor presentations
- **Backtest methodology**: Advances in Financial Machine Learning (López de Prado)

## Disclaimer

This framework is for research and educational purposes only. It is not investment advice. Past performance does not guarantee future results. Trading involves risk of loss.

All data is sourced from Yahoo Finance (yfinance library), which may contain errors or delays. Hedge ratios are manually inputted and require verification against official company filings.

**Use at your own risk.**
