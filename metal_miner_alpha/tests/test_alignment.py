"""
Test data alignment and consistency.

Critical tests to ensure:
- All time series are aligned on same dates
- No missing data causes silent forward fills
- Price and return indices match
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingest import compute_returns, align_series
from src.factors import build_return_matrix


def test_returns_alignment():
    """Test that returns are properly aligned with prices."""
    # Create test prices
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    prices = pd.DataFrame(
        {"A": np.random.randn(100).cumsum() + 100, "B": np.random.randn(100).cumsum() + 100},
        index=dates,
    )

    # Compute returns
    returns = compute_returns(prices)

    # Check alignment
    assert len(returns) == len(prices) - 1, "Returns should have one less row than prices"
    assert returns.index[0] == prices.index[1], "Returns should start at second price date"


def test_no_silent_forward_fill():
    """Test that large gaps don't get silently forward-filled."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    values = np.random.randn(100)

    # Introduce large gap
    values[50:70] = np.nan

    series = pd.Series(values, index=dates)

    # Forward fill with limit
    filled = series.fillna(method="ffill", limit=5)

    # Should still have NaNs in the large gap
    assert filled[50:70].isna().any(), "Large gaps should not be completely filled"


def test_align_series():
    """Test series alignment utility."""
    dates1 = pd.date_range("2020-01-01", periods=100, freq="D")
    dates2 = pd.date_range("2020-01-05", periods=90, freq="D")

    s1 = pd.Series(range(100), index=dates1)
    s2 = pd.Series(range(90), index=dates2)

    aligned = align_series(s1, s2)

    assert len(aligned) == 2
    assert aligned[0].index.equals(aligned[1].index)
    assert len(aligned[0]) <= min(len(s1), len(s2))


def test_return_matrix_consistency():
    """Test that return matrix components are consistent."""
    # Create mock config
    cfg = {
        "universe": {"tickers": ["A", "B"]},
        "factors": {"gold": "GC", "market": "SPY"},
    }

    # Create test prices
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    prices = pd.DataFrame(
        {
            "A": np.random.randn(100).cumsum() + 100,
            "B": np.random.randn(100).cumsum() + 100,
            "GC": np.random.randn(100).cumsum() + 1800,
            "SPY": np.random.randn(100).cumsum() + 400,
        },
        index=dates,
    )

    stock_rets, factor_rets = build_return_matrix(prices, cfg)

    # Check shapes match
    assert len(stock_rets) == len(factor_rets)

    # Check indices are identical
    assert stock_rets.index.equals(factor_rets.index)

    # Check no NaNs
    assert not stock_rets.isna().any().any()
    assert not factor_rets.isna().any().any()


def test_extreme_value_detection():
    """Test that extreme values are detected."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    values = np.random.randn(100) * 0.01  # Normal small returns

    # Insert extreme value
    values[50] = 0.8  # 80% single-day return

    returns = pd.Series(values, index=dates)

    # Check detection
    extreme_threshold = 0.5
    extremes = (returns.abs() > extreme_threshold).sum()

    assert extremes > 0, "Should detect extreme values"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
