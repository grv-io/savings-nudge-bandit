"""Shared experiment loop: play a set of strategies through many customers' histories.

For each random seed, and for each sampled customer:
  - build that customer's hidden acceptance chances (simulator)
  - draw their coin flips once (shared by all strategies = fair comparison)
  - play every strategy through their full purchase history
Returns one row per (seed, customer, strategy) plus regret curves for plotting.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import data
from .nudges import N_ARMS
from .runner import run
from .simulator import Population

CURVE_LEN = 700  # every customer has at least 723 purchases, so all can be averaged up to here
METRICS = ["accept_rate", "regret_per_100", "regret_inr_per_100", "saved_inr_per_year"]


def evaluate(make_strategies, n_users: int = 150, n_seeds: int = 5, world_seed: int = 0, verbose=True,
             pool=None, taste_sd: float | None = None, growth: bool = False):
    """make_strategies(rng, true_probs, values, person) -> list of policy objects (fresh per customer).

    person = what an app knows at sign-up: {"customer_id", "age", "is_female"}.
    pool   = which customers may be sampled (e.g. only the test customers); default all.
    taste_sd = how much people differ from their "type" (default: the simulator's 0.6).
    growth = also compute what each person's savings grow into (7% steady + 1,000 random markets).
    """
    from .nudges import rupees_saved_all

    df = data.load()
    kw = {} if taste_sd is None else {"taste_sd": taste_sd}
    pop = Population(n_customers=int(df["customer_id"].max()) + 1, world_seed=world_seed, **kw)
    groups = {c: g for c, g in df.groupby("customer_id", sort=True)}
    years = (df["ts"].max() - df["ts"].min()).days / 365.25
    if growth:
        from .growth import market_growth_factors
        day0 = df["ts"].min().normalize()
        n_days = (df["ts"].max().normalize() - day0).days + 1
        # what Rs 1 deposited on each day is worth at the end: steady 7% a year, and 1,000 random markets
        steady_factor = (1.07 ** (1 / 365)) ** np.arange(n_days)[::-1]
        market_factor = market_growth_factors(n_days, n_paths=1000, seed=7)

    rows, curves, curves_inr = [], {}, {}
    t0 = time.time()
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        candidates = sorted(groups) if pool is None else sorted(pool)
        users = rng.choice(candidates, size=min(n_users, len(candidates)), replace=False)
        for u in users:
            g = groups[u]
            probs = pop.stream(g)
            flips = rng.random((len(g), N_ARMS))
            ctx = g["context"].to_numpy()
            amt = g["amt_inr"].to_numpy()
            values = rupees_saved_all(amt)
            day_idx = (g["ts"].dt.normalize() - day0).dt.days.to_numpy() if growth else None
            person = {"customer_id": int(u), "age": int(g["age"].iat[0]), "is_female": int(g["is_female"].iat[0])}
            for pol in make_strategies(np.random.default_rng(rng.integers(2**32)), probs, values, person):
                r = run(pol, ctx, probs, flips, amt)
                rows.append({
                    "seed": seed, "customer": int(u), "strategy": pol.name, "decisions": len(g),
                    "accept_rate": r.accepted.mean(),
                    "regret_per_100": 100 * r.regret.mean(),
                    "regret_inr_per_100": 100 * r.regret_inr.mean(),
                    "saved_inr_per_year": r.saved_inr.sum() / years,
                    "regret_first100_per_100": 100 * r.regret[:100].mean(),
                    "regret_last_quarter_per_100": 100 * r.regret[-len(g) // 4:].mean(),
                })
                if growth:
                    dep = np.bincount(day_idx, weights=r.saved_inr, minlength=n_days)
                    mv = market_factor @ dep
                    rows[-1].update({
                        "saved_total_inr": dep.sum(),
                        "grown_steady_7pct_inr": float(steady_factor @ dep),
                        "grown_market_p10_inr": float(np.percentile(mv, 10)),
                        "grown_market_p50_inr": float(np.percentile(mv, 50)),
                        "grown_market_p90_inr": float(np.percentile(mv, 90)),
                    })
                curves.setdefault(pol.name, []).append(np.cumsum(r.regret[:CURVE_LEN]))
                curves_inr.setdefault(pol.name, []).append(np.cumsum(r.regret_inr[:CURVE_LEN]))
        if verbose:
            print(f"seed {seed} done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), curves, curves_inr


def summarise(res: pd.DataFrame, sort_by: str = "regret_per_100") -> pd.DataFrame:
    """Average over customers within each seed, then mean and std across seeds."""
    metrics = [c for c in res.columns if c not in ("seed", "customer", "strategy", "decisions")]
    per_seed = res.groupby(["strategy", "seed"])[metrics].mean()
    s = per_seed.groupby("strategy").agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.sort_values(f"{sort_by}_mean")
