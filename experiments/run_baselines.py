"""Step 3 experiment: how well do the simple strategies do?

Run from the project root:
    .venv/Scripts/python experiments/run_baselines.py              (150 customers x 5 seeds, ~1.5 min)
    .venv/Scripts/python experiments/run_baselines.py --users 20 --seeds 1   (quick check)

Writes outputs/step3_baselines_summary.csv and outputs/step3_regret_curve.png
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
from nudge.policies import UCB1, AlwaysRoundUp, EpsilonGreedy, Oracle, RandomPolicy  # noqa: E402


def strategies(rng, true_probs, values, person=None):
    return [Oracle(rng, true_probs), RandomPolicy(rng), AlwaysRoundUp(rng),
            EpsilonGreedy(rng, epsilon=0.1), UCB1(rng)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    res, curves, _ = evaluate(strategies, args.users, args.seeds)
    summary = summarise(res)
    oracle_saved = summary.loc["oracle", "saved_inr_per_year_mean"]
    summary["pct_of_oracle_savings"] = 100 * summary["saved_inr_per_year_mean"] / oracle_saved

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    summary.round(4).to_csv(out / "step3_baselines_summary.csv")
    print(summary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in summary.index:
        if name != "oracle":
            ax.plot(np.mean(curves[name], axis=0), label=name)
    ax.set_xlabel("purchases so far (one nudge per purchase)")
    ax.set_ylabel("total regret so far (missed yes-chances)")
    ax.set_title(f"Step 3 baselines: regret while learning ({args.users} customers x {args.seeds} seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "step3_regret_curve.png", dpi=150)


if __name__ == "__main__":
    main()
