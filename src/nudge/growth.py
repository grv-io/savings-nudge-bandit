"""Step 6 (part): what do the saved rupees grow into?

Every accepted nudge deposits rupees on that purchase's date. We invest each deposit
the same day and let it grow until the end of the 2-year history.

Two views:
  * steady:  a fixed 7% a year (think: a conservative debt/hybrid fund), compounded daily
  * market:  Monte Carlo with random daily returns, 12% a year average and 15% yearly
             volatility (a broad equity index fund, roughly), 1,000 simulated markets.
             Shows the range of outcomes, not just one number.

These return assumptions are illustrative, not advice or forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_deposits(ts: pd.Series, saved_inr: np.ndarray, start, end) -> np.ndarray:
    """Sum deposits per calendar day from start to end (inclusive)."""
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    per_day = pd.Series(saved_inr, index=pd.to_datetime(ts).dt.normalize()).groupby(level=0).sum()
    return per_day.reindex(days, fill_value=0.0).to_numpy()


def steady_value(deposits: np.ndarray, annual_rate: float = 0.07) -> float:
    """Final value when every deposit grows at a fixed yearly rate, compounded daily."""
    daily = (1 + annual_rate) ** (1 / 365) - 1
    days_left = np.arange(len(deposits))[::-1]          # days each deposit stays invested
    return float(np.sum(deposits * (1 + daily) ** days_left))


def market_growth_factors(n_days: int, n_paths: int = 1000, annual_mean: float = 0.12,
                          annual_vol: float = 0.15, seed: int = 0) -> np.ndarray:
    """(n_paths, n_days): what Rs 1 deposited on day d is worth at the end, in each random market."""
    rng = np.random.default_rng(seed)
    mu = annual_mean / 365
    sigma = annual_vol / np.sqrt(365)
    rets = rng.normal(mu, sigma, size=(n_paths, n_days))
    growth_to_end = np.exp(np.cumsum(np.log1p(rets[:, ::-1]), axis=1))[:, ::-1]  # returns of day d..end
    # a deposit on day d earns the returns of days d+1 .. end
    return np.concatenate([growth_to_end[:, 1:], np.ones((n_paths, 1))], axis=1)


def market_values(deposits: np.ndarray, n_paths: int = 1000, annual_mean: float = 0.12,
                  annual_vol: float = 0.15, seed: int = 0) -> np.ndarray:
    """Final value under n_paths random markets (one daily return per calendar day)."""
    return market_growth_factors(len(deposits), n_paths, annual_mean, annual_vol, seed) @ deposits
