"""Step 5 experiment: does the XGBoost head start fix the cold-start problem?

Phase A  train XGBoost on random-policy logs of the 300 TRAIN customers;
         measure AUC on logs of the 150 VALIDATION customers (people it never saw).
Phase B  choose the head-start strength k (imaginary answers) on VALIDATION customers only.
Phase C  final comparison on TEST customers only (458 people never used for anything else).

Run from the project root:  .venv/Scripts/python experiments/run_step5.py   (~7 min)
Writes outputs/step5_*.csv / .json / .png
"""

from __future__ import annotations

import json
import sys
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
from nudge.head_start import (FEATURES, beta_prior, evaluate_model, lookup_table, make_logs,  # noqa: E402
                              predict_table, split_customers, train_model)
from nudge.nudges import N_ARMS  # noqa: E402
from nudge.data import N_CONTEXTS  # noqa: E402
from nudge.policies import (UCB1, AlwaysRoundUp, EpsilonGreedy, ModelGreedy, Oracle,  # noqa: E402
                            ThompsonSampling)
from nudge.simulator import Population  # noqa: E402

OUT = ROOT / "outputs"
K_GRID = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]


def main():
    OUT.mkdir(exist_ok=True)
    df = data.load()
    pop = Population(n_customers=int(df["customer_id"].max()) + 1, world_seed=0)
    train_ids, val_ids, test_ids = split_customers(df["customer_id"].unique())
    print(f"customers: {len(train_ids)} train, {len(val_ids)} validation, {len(test_ids)} test")

    # ---------------- Phase A: the model ----------------
    logs_train = make_logs(df, train_ids, pop, seed=0)
    logs_val = make_logs(df, val_ids, pop, seed=1)
    model = train_model(logs_train)
    metrics = evaluate_model(model, logs_val, lookup_table(logs_train))
    metrics.update({"train_rows": len(logs_train), "val_rows": len(logs_val)})
    (OUT / "step5_model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("model:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    imp.plot.barh(ax=ax, color="#2563eb")
    ax.set_title("XGBoost: which features matter (gain share)")
    fig.tight_layout(); fig.savefig(OUT / "step5_feature_importance.png", dpi=150); plt.close(fig)

    global_rate = float(logs_train["accepted"].mean())  # for the "realistic flat prior" comparison
    cache = {}

    def p_table(person):
        c = person["customer_id"]
        if c not in cache:
            cache[c] = predict_table(model, person["age"], person["is_female"])
        return cache[c]

    def ts_xgb(rng, person, k, mode):
        a, b = beta_prior(p_table(person), k)
        ts = ThompsonSampling(rng, mode=mode, prior_yes=a, prior_no=b)
        ts.name = f"thompson_xgb_k{k:g}" + ("_money" if mode == "money" else "")
        return ts

    # ---------------- Phase B: choose k on validation customers ----------------
    def k_sweep(rng, probs, values, person):
        return [ts_xgb(rng, person, k, m) for k in K_GRID for m in ("habit", "money")]

    res_k, _, _ = evaluate(k_sweep, n_users=60, n_seeds=2, pool=val_ids)
    sk = summarise(res_k)
    sk.round(4).to_csv(OUT / "step5_k_sweep_validation.csv")
    habit_rows = sk[~sk.index.str.endswith("_money")]
    money_rows = sk[sk.index.str.endswith("_money")]
    k_habit = float(habit_rows["regret_per_100_mean"].idxmin().split("_k")[1])
    k_money = float(money_rows["regret_inr_per_100_mean"].idxmin().split("_k")[1].replace("_money", ""))
    print(sk[["regret_per_100_mean", "regret_inr_per_100_mean"]].round(3).to_string())
    print(f"chosen on validation: k_habit={k_habit:g}, k_money={k_money:g}")

    # ---------------- Phase C: final test ----------------
    def final(rng, probs, values, person):
        ga, gb = np.full((N_CONTEXTS, N_ARMS), 2 * global_rate), np.full((N_CONTEXTS, N_ARMS), 2 * (1 - global_rate))
        glob_h = ThompsonSampling(rng, prior_yes=ga, prior_no=gb); glob_h.name = "thompson_global_prior"
        glob_m = ThompsonSampling(rng, mode="money", prior_yes=ga, prior_no=gb); glob_m.name = "thompson_global_prior_money"
        return [
            Oracle(rng, probs), Oracle(rng, probs, values),
            # habit mode
            AlwaysRoundUp(rng), EpsilonGreedy(rng, 0.1), ThompsonSampling(rng), glob_h,
            ModelGreedy(rng, p_table(person)), ts_xgb(rng, person, k_habit, "habit"),
            # money mode
            EpsilonGreedy(rng, 0.1, mode="money"), UCB1(rng, mode="money"),
            ThompsonSampling(rng, mode="money"), glob_m,
            ModelGreedy(rng, p_table(person), mode="money"), ts_xgb(rng, person, k_money, "money"),
        ]

    res, curves, curves_inr = evaluate(final, n_users=150, n_seeds=5, pool=test_ids)
    s = summarise(res)
    s["pct_of_best_possible_savings"] = 100 * s["saved_inr_per_year_mean"] / s.loc["oracle_money", "saved_inr_per_year_mean"]
    s.round(4).to_csv(OUT / "step5_test_summary.csv")
    cols = ["accept_rate_mean", "regret_per_100_mean", "regret_per_100_std", "regret_inr_per_100_mean",
            "regret_inr_per_100_std", "saved_inr_per_year_mean", "pct_of_best_possible_savings"]
    pd.set_option("display.width", 200)
    print(s[cols].round(3).to_string())

    habit = ["always_round_up", "eps_greedy_0.1", "thompson_habit", "thompson_global_prior",
             "model_greedy", f"thompson_xgb_k{k_habit:g}"]
    money = ["always_round_up", "ucb1_money", "thompson_money", "thompson_global_prior_money",
             "model_greedy_money", f"thompson_xgb_k{k_money:g}_money"]
    for names, cv, ylabel, fname, title in [
        (habit, curves, "total habit regret (missed yes-chances)", "step5_regret_habit.png", "Habit mode"),
        (money, curves_inr, "total money regret (expected Rs missed)", "step5_regret_money.png", "Money mode"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for n in names:
            ax.plot(np.mean(cv[n], axis=0), label=n, lw=2.6 if "xgb" in n else 1.5)
        ax.set_xlabel("purchases so far (one nudge per purchase)"); ax.set_ylabel(ylabel)
        ax.set_title(f"{title}: test customers (150 x 5 seeds)"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(OUT / fname, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
