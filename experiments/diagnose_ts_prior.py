"""Step 4 diagnostic: WHY does Thompson Sampling (habit mode) lose to epsilon-greedy here?

Hypothesis: the flat starting belief Beta(1,1) has an average of 50%, but real yes-rates
are ~15%. So every untried nudge looks far better than it is, and TS keeps "checking"
each of the 5 nudges in each of the 30 situations until enough NOs pile up - that is
optimistic over-exploration, paid for with ~73 purchases per situation.

Test: give TS a weak but realistic starting belief - "nudges usually get ~15% yes" -
worth only 2 imaginary answers: Beta(0.3, 1.7). This uses NO knowledge about the person
or the situation (same prior everywhere), so it is not cheating. If the hypothesis is
right, regret should drop clearly.

Run: .venv/Scripts/python experiments/diagnose_ts_prior.py   (~1 min)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nudge.data import N_CONTEXTS  # noqa: E402
from nudge.experiment import evaluate, summarise  # noqa: E402
from nudge.nudges import N_ARMS  # noqa: E402
from nudge.policies import AlwaysRoundUp, EpsilonGreedy, ThompsonSampling  # noqa: E402

SHAPE = (N_CONTEXTS, N_ARMS)


def prior(mean, strength):
    return np.full(SHAPE, mean * strength), np.full(SHAPE, (1 - mean) * strength)


def strategies(rng, probs, values, person=None):
    out = [AlwaysRoundUp(rng), EpsilonGreedy(rng, 0.1), ThompsonSampling(rng)]
    for mean, k in [(0.15, 2), (0.15, 5)]:
        a, b = prior(mean, k)
        ts = ThompsonSampling(rng, prior_yes=a, prior_no=b)
        ts.name = f"thompson_prior_{int(mean*100)}pct_x{k}"
        out.append(ts)
    return out


res, _, _ = evaluate(strategies, n_users=60, n_seeds=3)
s = summarise(res)[["accept_rate_mean", "regret_per_100_mean", "regret_per_100_std"]]
print(s.round(3).to_string())
s.round(4).to_csv(ROOT / "outputs" / "step4_diagnose_prior.csv")
