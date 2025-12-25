"""
Rolling multi-factor regression models.

Responsibilities:
- Fit rolling regressions for each stock against factor returns
- Support robust regression (Huber) to reduce outlier impact
- Store betas, residuals, and fit statistics
- Enforce strict no-lookahead: regression at date t uses only data up to t
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor
from scipy import stats


@dataclass
class RegressionResult:
    """Container for single regression result."""

    date: pd.Timestamp
    ticker: str
    window: int
    betas: Dict[str, float]  # factor_name -> beta
    alpha: float
    residual: float  # actual return - predicted return
    r_squared: float
    n_obs: int


class RollingFactorModel:
    """
    Rolling multi-factor model for one stock.

    Fits: r_stock(t) = alpha + sum(beta_i * r_factor_i(t)) + epsilon(t)
    """

    def __init__(
        self,
        ticker: str,
        stock_returns: pd.Series,
        factor_returns: pd.DataFrame,
        window: int = 63,
        robust: bool = True,
        min_obs: int = 40,
    ):
        """
        Initialize rolling model.

        Args:
            ticker: Stock ticker
            stock_returns: Series of stock returns
            factor_returns: DataFrame of factor returns (aligned index)
            window: Rolling window size in days
            robust: Use Huber regression if True, else OLS
            min_obs: Minimum observations required to fit
        """
        self.ticker = ticker
        self.stock_returns = stock_returns
        self.factor_returns = factor_returns
        self.window = window
        self.robust = robust
        self.min_obs = min_obs

        # Align data
        common_idx = stock_returns.index.intersection(factor_returns.index)
        self.stock_returns = stock_returns.loc[common_idx]
        self.factor_returns = factor_returns.loc[common_idx]

        # Results storage
        self.results: List[RegressionResult] = []
        self.betas_df: Optional[pd.DataFrame] = None
        self.residuals: Optional[pd.Series] = None

    def fit_rolling(self) -> None:
        """
        Fit rolling regressions over the entire time series.

        For each date t, use data from [t-window, t-1] to predict return at t.
        Store results for analysis.
        """
        dates = self.stock_returns.index
        factor_names = self.factor_returns.columns.tolist()

        results = []
        betas_list = []
        residuals_dict = {}

        for i in range(self.window, len(dates)):
            date_t = dates[i]

            # Data up to t-1 (no lookahead)
            train_end = i  # Exclusive, so this is up to i-1
            train_start = max(0, train_end - self.window)

            y_train = self.stock_returns.iloc[train_start:train_end].values
            X_train = self.factor_returns.iloc[train_start:train_end].values

            # Skip if insufficient data
            if len(y_train) < self.min_obs:
                continue

            # Fit model
            if self.robust:
                model = HuberRegressor(epsilon=1.35, max_iter=100)
            else:
                model = LinearRegression()

            try:
                model.fit(X_train, y_train)
            except Exception as e:
                print(f"Fit failed for {self.ticker} at {date_t}: {e}")
                continue

            # Predict return at t
            y_actual = self.stock_returns.iloc[i]
            X_current = self.factor_returns.iloc[i:i+1].values
            y_pred = model.predict(X_current)[0]
            residual = y_actual - y_pred

            # Compute R²
            y_pred_train = model.predict(X_train)
            ss_res = np.sum((y_train - y_pred_train) ** 2)
            ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

            # Store betas
            betas = dict(zip(factor_names, model.coef_))
            alpha = model.intercept_ if hasattr(model, "intercept_") else 0.0

            result = RegressionResult(
                date=date_t,
                ticker=self.ticker,
                window=self.window,
                betas=betas,
                alpha=alpha,
                residual=residual,
                r_squared=r_squared,
                n_obs=len(y_train),
            )

            results.append(result)

            # Collect for DataFrame
            beta_row = {"date": date_t, "ticker": self.ticker}
            beta_row.update({f"{name}_beta": val for name, val in betas.items()})
            beta_row["alpha"] = alpha
            beta_row["r_squared"] = r_squared
            betas_list.append(beta_row)

            residuals_dict[date_t] = residual

        self.results = results
        self.betas_df = pd.DataFrame(betas_list).set_index("date")
        self.residuals = pd.Series(residuals_dict, name=self.ticker)

        print(f"  {self.ticker}: {len(results)} regressions fitted")


def fit_rolling_models(
    stock_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    cfg: Dict,
    hedge_policy: pd.DataFrame,
) -> Dict[str, RollingFactorModel]:
    """
    Fit rolling models for all stocks.

    Args:
        stock_returns: DataFrame of stock returns
        factor_returns: DataFrame of factor returns
        cfg: Configuration dictionary
        hedge_policy: Hedge policy DataFrame (for future effective beta calc)

    Returns:
        Dictionary of ticker -> RollingFactorModel
    """
    windows = cfg["model"]["windows"]
    robust = cfg["model"].get("robust", True)
    min_obs = cfg["model"].get("min_obs", 40)

    # Use first window for now (could extend to multiple windows)
    window = windows[0]

    print(f"\nFitting rolling models (window={window}, robust={robust})...")

    models = {}

    for ticker in stock_returns.columns:
        model = RollingFactorModel(
            ticker=ticker,
            stock_returns=stock_returns[ticker],
            factor_returns=factor_returns,
            window=window,
            robust=robust,
            min_obs=min_obs,
        )
        model.fit_rolling()
        models[ticker] = model

    print(f"\nCompleted {len(models)} models")

    return models


def extract_betas(models: Dict[str, RollingFactorModel]) -> pd.DataFrame:
    """
    Extract beta time series from all models into single DataFrame.

    Args:
        models: Dictionary of fitted models

    Returns:
        DataFrame with MultiIndex (date, ticker) and columns for each beta
    """
    all_betas = []

    for ticker, model in models.items():
        if model.betas_df is not None:
            df = model.betas_df.copy()
            df["ticker"] = ticker
            all_betas.append(df)

    if not all_betas:
        return pd.DataFrame()

    combined = pd.concat(all_betas, ignore_index=False)
    combined = combined.reset_index().set_index(["date", "ticker"])

    return combined


def extract_residuals(models: Dict[str, RollingFactorModel]) -> pd.DataFrame:
    """
    Extract residual time series from all models.

    Args:
        models: Dictionary of fitted models

    Returns:
        DataFrame with index=dates, columns=tickers, values=residuals
    """
    residuals = {}

    for ticker, model in models.items():
        if model.residuals is not None:
            residuals[ticker] = model.residuals

    return pd.DataFrame(residuals)
