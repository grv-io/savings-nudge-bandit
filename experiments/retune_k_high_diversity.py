"""Step 6 follow-up: in a world where people differ a lot from their type (taste_sd = 1.5),
the head start with k = 200 (chosen for taste_sd = 0.6) lost to a cold-start Thompson Sampling.

Question: is that a flaw of the head start, or of using the wrong k? Re-choose k on the
VALIDATION customers of this world (same procedure as step 5), then score on TEST customers.

Run: .venv/Scripts/python experiments/retune_k_high_diversity.py   (~4 min)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nudge import data  # noqa: E402
from nudge.experiment import evaluate, summarise  # noqa: E402
from nudge.head_start import beta_prior, make_logs, predict_table, split_customers, train_model  # noqa: E402
from nudge.policies import Oracle, ThompsonSampling  # noqa: E402
from nudge.simulator import Population  # noqa: E402

TSD = 1.5
K_GRID = [2, 5, 10, 20, 50, 200]

df = data.load()
train_ids, val_ids, test_ids = split_customers(df["customer_id"].unique())
pop = Population(int(df["customer_id"].max()) + 1, world_seed=0, taste_sd=TSD)
model = train_model(make_logs(df, train_ids, pop, seed=0))
cache = {}


def ts_xgb(rng, person, k, mode):
    c = person["customer_id"]
    if c not in cache:
        cache[c] = predict_table(model, person["age"], person["is_female"])
    a, b = beta_prior(cache[c], k)
    ts = ThompsonSampling(rng, mode=mode, prior_yes=a, prior_no=b)
    ts.name = f"thompson_xgb_k{k:g}" + ("_money" if mode == "money" else "")
    return ts


sweep, _, _ = evaluate(lambda rng, p, v, person: [ts_xgb(rng, person, k, m) for k in K_GRID for m in ("habit", "money")],
                       n_users=60, n_seeds=2, pool=val_ids, taste_sd=TSD, verbose=False)
sk = summarise(sweep)
k_h = float(sk[~sk.index.str.endswith("_money")]["regret_per_100_mean"].idxmin().split("_k")[1])
k_m = float(sk[sk.index.str.endswith("_money")]["regret_inr_per_100_mean"].idxmin().split("_k")[1].replace("_money", ""))
print(sk[["regret_per_100_mean", "regret_inr_per_100_mean"]].round(2).to_string())
print(f"taste_sd={TSD}: k chosen on validation -> habit {k_h:g}, money {k_m:g}")


def final(rng, p, v, person):
    return [Oracle(rng, p, v), ThompsonSampling(rng), ThompsonSampling(rng, mode="money"),
            ts_xgb(rng, person, 200, "habit"), ts_xgb(rng, person, 200, "money"),
            ts_xgb(rng, person, k_h, "habit"), ts_xgb(rng, person, k_m, "money")]


res, _, _ = evaluate(final, n_users=60, n_seeds=3, pool=test_ids, taste_sd=TSD, verbose=False)
s = summarise(res)
s["pct_of_best_possible_savings"] = 100 * s["saved_inr_per_year_mean"] / s.loc["oracle_money", "saved_inr_per_year_mean"]
out = s[["regret_per_100_mean", "regret_per_100_std", "regret_inr_per_100_mean", "pct_of_best_possible_savings"]]
print(out.round(2).to_string())
out.round(4).to_csv(ROOT / "outputs" / "step6_retune_k_high_diversity.csv")
