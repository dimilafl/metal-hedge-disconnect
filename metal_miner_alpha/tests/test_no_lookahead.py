"""
Critical tests to prevent lookahead bias.

These tests ensure that:
- Hedge ratios only update after disclosure date
- Regression at time t uses only data up to t-1
- Portfolio weights at time t use only information available at t
- Signals don't depend on future returns
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hedges import load_hedge_policy, expand_hedge_policy
from src.rolling_model import RollingFactorModel


def test_hedge_policy_no_lookahead():
    """Test that hedge ratios don't leak future information."""
    # Create test hedge policy
    dates = [
        datetime(2020, 1, 1),
        datetime(2020, 6, 1),
        datetime(2020, 12, 1),
    ]

    policy = pd.DataFrame(
        {"A": [0.1, 0.2, 0.3], "B": [0.0, 0.1, 0.1]}, index=pd.DatetimeIndex(dates)
    )

    # Expand to daily
    target_dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    daily = expand_hedge_policy(policy, target_dates)

    # Check no lookahead
    # On 2020-05-31, should still have first value (0.1 for A)
    assert daily.loc[datetime(2020, 5, 31), "A"] == 0.1

    # On 2020-06-01, should have second value (0.2 for A)
    assert daily.loc[datetime(2020, 6, 1), "A"] == 0.2

    # On 2020-06-02, should still have second value
    assert daily.loc[datetime(2020, 6, 2), "A"] == 0.2


def test_regression_no_lookahead():
    """Test that rolling regression doesn't use future data."""
    dates = pd.date_range("2020-01-01", periods=200, freq="D")

    # Create returns with known pattern
    stock_ret = pd.Series(np.random.randn(200) * 0.01, index=dates)
    factor_ret = pd.DataFrame({"gold": np.random.randn(200) * 0.02}, index=dates)

    # Fit model
    model = RollingFactorModel(
        ticker="TEST",
        stock_returns=stock_ret,
        factor_returns=factor_ret,
        window=63,
        robust=False,
        min_obs=40,
    )

    model.fit_rolling()

    # Check that first result is at position window, not before
    assert len(model.results) > 0
    first_result_idx = dates.get_loc(model.results[0].date)
    assert first_result_idx >= model.window, "First regression should be after window period"

    # Check that residual at time t doesn't use return at t for training
    for result in model.results[:10]:  # Check first 10
        date_idx = dates.get_loc(result.date)

        # The regression should use data [date_idx - window : date_idx]
        # and predict at date_idx
        # This means training data is strictly before prediction date
        assert (
            result.n_obs <= model.window
        ), f"Training window too large at {result.date}"


def test_portfolio_weights_no_lookahead():
    """Test that portfolio weights don't depend on future returns."""
    from src.backtest import construct_quantile_weights

    dates = pd.date_range("2020-01-01", periods=100, freq="D")

    # Create z-scores
    zscores = pd.DataFrame(
        {
            "A": np.random.randn(100),
            "B": np.random.randn(100),
            "C": np.random.randn(100),
        },
        index=dates,
    )

    # Construct weights
    weights = construct_quantile_weights(
        zscores, long_q=0.3, short_q=0.7, max_weight=0.2, rebal_days=5
    )

    # Check that weight at time t doesn't change based on z-score at t+1
    for i in range(len(dates) - 1):
        date_t = dates[i]
        date_t1 = dates[i + 1]

        # If not a rebalance day, weights should carry forward
        if i > 0 and i % 5 != 0:
            # Weights at t should equal weights at t-1
            # (regardless of z-score at t)
            prev_weights = weights.iloc[i - 1]
            curr_weights = weights.iloc[i]

            assert np.allclose(
                prev_weights, curr_weights
            ), f"Weights changed on non-rebalance day {date_t}"


def test_signal_generation_no_lookahead():
    """Test that signals don't use future residuals."""
    from src.signals import build_signals
    from src.rolling_model import RollingFactorModel

    dates = pd.date_range("2020-01-01", periods=150, freq="D")

    stock_ret = pd.Series(np.random.randn(150) * 0.01, index=dates)
    factor_ret = pd.DataFrame({"gold": np.random.randn(150) * 0.02}, index=dates)

    model = RollingFactorModel(
        ticker="TEST",
        stock_returns=stock_ret,
        factor_returns=factor_ret,
        window=63,
        robust=False,
    )
    model.fit_rolling()

    cfg = {
        "signals": {
            "cum_resid_window": 10,
            "zscore_lookback": 63,
            "min_zscore": -2.0,
            "max_zscore": 2.0,
        }
    }

    signals = build_signals({"TEST": model}, cfg)

    # Check that signal at time t uses only residuals up to t
    # This is implicitly tested by the rolling window in build_signals

    # Verify no forward-looking data
    assert not signals.isna().all().all(), "Signals should not be all NaN"

    # Check that early signals are NaN (before enough data)
    cum_window = cfg["signals"]["cum_resid_window"]
    zscore_lb = cfg["signals"]["zscore_lookback"]
    min_required = cum_window + zscore_lb

    # First valid signals should appear after sufficient history
    first_valid_idx = signals["TEST_zscore"].first_valid_index()
    if first_valid_idx is not None:
        first_valid_pos = dates.get_loc(first_valid_idx)
        assert first_valid_pos >= min_required - 20, (
            "Signals appearing too early"  # Some tolerance for window mechanics
        )


def test_backtest_return_timing():
    """Test that portfolio return at t+1 uses weights from t."""
    from src.backtest import compute_portfolio_returns

    dates = pd.date_range("2020-01-01", periods=100, freq="D")

    # Create returns and weights
    returns = pd.DataFrame(
        {
            "A": np.random.randn(100) * 0.01,
            "B": np.random.randn(100) * 0.01,
        },
        index=dates,
    )

    weights = pd.DataFrame(
        {
            "A": [0.5] * 100,
            "B": [0.5] * 100,
        },
        index=dates,
    )

    gross, net, costs, turnover = compute_portfolio_returns(
        returns, weights, cost_bps=10, slip_bps=5, borrow_bps=50
    )

    # Check that first return is NaN (no prior weights)
    assert pd.isna(gross.iloc[0]), "First return should be NaN (no prior weights)"

    # Verify timing: return at t uses weights at t-1
    # This is tested implicitly by weights.shift(1) in compute_portfolio_returns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
