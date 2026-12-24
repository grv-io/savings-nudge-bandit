"""Step 4 experiment: Thompson Sampling (habit mode + money mode) vs the step 3 baselines.

Run from the project root:
    .venv/Scripts/python experiments/run_step4.py            (150 customers x 5 seeds, ~3 min)
    .venv/Scripts/python experiments/run_step4.py --users 20 --seeds 1

Writes outputs/step4_summary.csv, outputs/step4_regret_habit.png, outputs/step4_regret_money.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nudge.experiment import evaluate, summarise  # noqa: E402
from nudge.policies import (UCB1, AlwaysRoundUp, EpsilonGreedy, Oracle, RandomPolicy,  # noqa: E402
                            ThompsonSampling)

STYLE = {  # keep colours stable across plots
    "random": "#ef4444", "always_round_up": "#6b7280",
    "eps_greedy_0.1": "#f59e0b", "ucb1": "#10b981", "thompson_habit": "#2563eb",
    "eps_greedy_0.1_money": "#f59e0b", "ucb1_money": "#10b981", "thompson_money": "#7c3aed",
}
HABIT = ["random", "always_round_up", "eps_greedy_0.1", "ucb1", "thompson_habit"]
MONEY = ["random", "always_round_up", "eps_greedy_0.1_money", "ucb1_money", "thompson_money"]


def strategies(rng, true_probs, values, person=None):
    return [
        Oracle(rng, true_probs), Oracle(rng, true_probs, values),
        RandomPolicy(rng), AlwaysRoundUp(rng),
        EpsilonGreedy(rng, epsilon=0.1), UCB1(rng), ThompsonSampling(rng, mode="habit"),
        EpsilonGreedy(rng, epsilon=0.1, mode="money"), UCB1(rng, mode="money"),
        ThompsonSampling(rng, mode="money"),
    ]


def plot(curves, names, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for n in names:
        ax.plot(np.mean(curves[n], axis=0), label=n, color=STYLE[n], lw=2.4 if n.startswith("thompson") else 1.5)
    ax.set_xlabel("purchases so far (one nudge per purchase)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    res, curves, curves_inr = evaluate(strategies, args.users, args.seeds)
    summary = summarise(res)
    summary["pct_of_best_possible_savings"] = (
        100 * summary["saved_inr_per_year_mean"] / summary.loc["oracle_money", "saved_inr_per_year_mean"])

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    summary.round(4).to_csv(out / "step4_summary.csv")
    cols = ["accept_rate_mean", "regret_per_100_mean", "regret_per_100_std",
            "regret_inr_per_100_mean", "saved_inr_per_year_mean", "pct_of_best_possible_savings"]
    print(summary[cols].round(3).to_string())

    tag = f"{args.users} customers x {args.seeds} seeds"
    plot(curves, HABIT, "total habit regret (missed yes-chances)",
         f"Habit mode: regret while learning ({tag})", out / "step4_regret_habit.png")
    plot(curves_inr, MONEY, "total money regret (expected Rs missed)",
         f"Money mode: regret while learning ({tag})", out / "step4_regret_money.png")


if __name__ == "__main__":
    main()
