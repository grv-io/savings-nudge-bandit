"""Step 6: final experiments.

Part 1  Final scoreboard on TEST customers, 150 x 10 seeds, with savings growth
        (what each strategy's savings are worth after the 2 years if invested).
Part 2  Robustness: what if people differ from their "type" more or less than we assumed?
        taste_sd in {0.3, 0.6 (default), 1.0, 1.5}. For each world the XGBoost model is
        retrained on that world's train logs; k stays at the value chosen in step 5
        (no re-tuning on test).

Needs step 5 to have run (reads the chosen k from outputs/step5_k_sweep_validation.csv).
Run: .venv/Scripts/python experiments/run_step6.py     (~15-20 min)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nudge import data  # noqa: E402
from nudge.experiment import evaluate, summarise  # noqa: E402
from nudge.head_start import beta_prior, make_logs, predict_table, split_customers, train_model  # noqa: E402
from nudge.policies import (UCB1, AlwaysRoundUp, EpsilonGreedy, ModelGreedy, Oracle,  # noqa: E402
                            RandomPolicy, ThompsonSampling)
from nudge.simulator import TASTE_SD, Population  # noqa: E402

OUT = ROOT / "outputs"


def chosen_k(path):
    sk = pd.read_csv(path, index_col=0)
    habit = sk[~sk.index.str.endswith("_money")]["regret_per_100_mean"].idxmin()
    money = sk[sk.index.str.endswith("_money")]["regret_inr_per_100_mean"].idxmin()
    return float(habit.split("_k")[1]), float(money.split("_k")[1].replace("_money", ""))


def build_model(df, train_ids, taste_sd):
    pop = Population(n_customers=int(df["customer_id"].max()) + 1, world_seed=0, taste_sd=taste_sd)
    return train_model(make_logs(df, train_ids, pop, seed=0))


def lineup(model, k_habit, k_money, full=True):
    cache = {}

    def table(person):
        c = person["customer_id"]
        if c not in cache:
            cache[c] = predict_table(model, person["age"], person["is_female"])
        return cache[c]

    def ts_xgb(rng, person, k, mode):
        a, b = beta_prior(table(person), k)
        ts = ThompsonSampling(rng, mode=mode, prior_yes=a, prior_no=b)
        ts.name = "thompson_xgb" + ("_money" if mode == "money" else "")
        return ts

    def make(rng, probs, values, person):
        core = [
            AlwaysRoundUp(rng), ThompsonSampling(rng), ModelGreedy(rng, table(person)),
            ts_xgb(rng, person, k_habit, "habit"),
            ThompsonSampling(rng, mode="money"), ModelGreedy(rng, table(person), mode="money"),
            ts_xgb(rng, person, k_money, "money"),
        ]
        if not full:
            return [Oracle(rng, probs, values)] + core
        return [Oracle(rng, probs), Oracle(rng, probs, values), RandomPolicy(rng),
                EpsilonGreedy(rng, 0.1), UCB1(rng),
                EpsilonGreedy(rng, 0.1, mode="money"), UCB1(rng, mode="money")] + core
    return make


def main():
    quick = "--quick" in sys.argv          # tiny smoke test: checks the script runs end to end
    n_users, n_seeds, rob_users, rob_seeds, levels = (10, 1, 8, 1, [0.6]) if quick else (150, 10, 60, 3, [0.3, 0.6, 1.0, 1.5])
    if quick:
        global OUT
        OUT = OUT / "_quick"; OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = data.load()
    train_ids, _, test_ids = split_customers(df["customer_id"].unique())
    k_habit, k_money = chosen_k(ROOT / "outputs" / "step5_k_sweep_validation.csv")
    print(f"using k_habit={k_habit:g}, k_money={k_money:g} (chosen on validation in step 5)")

    # ---------------- Part 1: final scoreboard + growth ----------------
    model = build_model(df, train_ids, TASTE_SD)
    res, curves, curves_inr = evaluate(lineup(model, k_habit, k_money), n_users=n_users, n_seeds=n_seeds,
                                       pool=test_ids, growth=True)
    s = summarise(res)
    s["pct_of_best_possible_savings"] = 100 * s["saved_inr_per_year_mean"] / s.loc["oracle_money", "saved_inr_per_year_mean"]
    s.round(4).to_csv(OUT / "step6_final_summary.csv")
    pd.set_option("display.width", 220)
    show = ["accept_rate_mean", "regret_per_100_mean", "regret_per_100_std", "regret_first100_per_100_mean",
            "regret_last_quarter_per_100_mean", "regret_inr_per_100_mean", "saved_inr_per_year_mean",
            "pct_of_best_possible_savings", "grown_steady_7pct_inr_mean", "grown_market_p10_inr_mean",
            "grown_market_p50_inr_mean", "grown_market_p90_inr_mean"]
    print(s[show].round(3).to_string())
    print(f"part 1 done ({time.time() - t0:.0f}s)")

    # growth chart (money-relevant strategies)
    names = ["always_round_up", "thompson_habit", "ucb1_money", "thompson_money", "model_greedy_money",
             "thompson_xgb_money", "oracle_money"]
    g = s.loc[names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(names))
    ax.bar(x - 0.2, g["saved_total_inr_mean"] / 1000, 0.4, label="saved (₹k, 2 years)", color="#94a3b8")
    p50 = g["grown_market_p50_inr_mean"] / 1000
    err = np.vstack([p50 - g["grown_market_p10_inr_mean"] / 1000, g["grown_market_p90_inr_mean"] / 1000 - p50])
    ax.bar(x + 0.2, p50, 0.4, yerr=err, capsize=4, label="grown in market (median, 10-90% range)", color="#2563eb")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("₹ thousand per person"); ax.set_title("What 2 years of nudges add up to (test customers)")
    ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    fig.savefig(OUT / "step6_savings_growth.png", dpi=150); plt.close(fig)

    for nm, cv, yl, fn, title in [
        (["always_round_up", "eps_greedy_0.1", "thompson_habit", "model_greedy", "thompson_xgb"],
         curves, "total habit regret (missed yes-chances)", "step6_regret_habit.png", "Habit mode"),
        (["always_round_up", "ucb1_money", "thompson_money", "model_greedy_money", "thompson_xgb_money"],
         curves_inr, "total money regret (expected ₹ missed)", "step6_regret_money.png", "Money mode"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for n in nm:
            ax.plot(np.mean(cv[n], axis=0), label=n, lw=2.6 if "xgb" in n else 1.5)
        ax.set_xlabel("purchases so far"); ax.set_ylabel(yl); ax.set_title(f"{title}: test customers (150 x 10 seeds)")
        ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(OUT / fn, dpi=150); plt.close(fig)

    # ---------------- Part 2: robustness to how different people are ----------------
    rows = []
    for tsd in levels:
        m = build_model(df, train_ids, tsd)
        r, _, _ = evaluate(lineup(m, k_habit, k_money, full=False), n_users=rob_users, n_seeds=rob_seeds,
                           pool=test_ids, taste_sd=tsd, verbose=False)
        sm = summarise(r)
        best = sm.loc["oracle_money", "saved_inr_per_year_mean"]
        for name, row in sm.iterrows():
            rows.append({"taste_sd": tsd, "strategy": name, "habit_regret_per_100": row["regret_per_100_mean"],
                         "money_regret_per_100": row["regret_inr_per_100_mean"],
                         "pct_of_best_possible_savings": 100 * row["saved_inr_per_year_mean"] / best})
        print(f"robustness taste_sd={tsd} done ({time.time() - t0:.0f}s)")
    rob = pd.DataFrame(rows)
    rob.round(3).to_csv(OUT / "step6_robustness.csv", index=False)
    print(rob.pivot(index="strategy", columns="taste_sd", values="habit_regret_per_100").round(2).to_string())
    print(rob.pivot(index="strategy", columns="taste_sd", values="pct_of_best_possible_savings").round(1).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for n in ["always_round_up", "thompson_habit", "model_greedy", "thompson_xgb"]:
        d = rob[rob.strategy == n]; axes[0].plot(d.taste_sd, d.habit_regret_per_100, "o-", label=n)
    for n in ["thompson_money", "model_greedy_money", "thompson_xgb_money"]:
        d = rob[rob.strategy == n]; axes[1].plot(d.taste_sd, d.pct_of_best_possible_savings, "o-", label=n)
    axes[0].set_title("Habit regret / 100 (lower = better)"); axes[1].set_title("% of best possible savings")
    for ax in axes:
        ax.set_xlabel("how different people are from their type (taste_sd)"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "step6_robustness.png", dpi=150); plt.close(fig)
    print(f"all done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
